(* The statements that a compiled model needs beyond what the frontend writes:
   reading the data, reading and constraining the parameters, writing the
   parameters and outputs, and transforming initial values.

   stanc3's C++ backend does this in Transform_Mir, together with work that
   only C++ needs: renaming identifiers that are C++ keywords, wrapping
   recursive Eigen arguments in eval(), declaring pos__, a second copy of the
   log density for reverse mode, unconstrain_array, OpenCL, and a block around
   every loop and branch body. None of that is done here. *)

open Middle

type stmt = Stmt.Located.t
type expr = Expr.Typed.t

(* The sizes that a constraining read takes. The Cholesky factor of a
   correlation matrix, a correlation matrix and a covariance matrix are square,
   so only the number of columns is given. *)
let read_constrain_dims constrain (st : expr SizedType.t) =
  let rec square_dims (st : expr SizedType.t) =
    match st with
    | SInt | SReal | SComplex | STuple _ -> []
    | SArray (t, dim) -> dim :: square_dims t
    | SVector (_, d) | SRowVector (_, d) | SComplexVector d | SComplexRowVector d
      ->
        [d]
    | SMatrix (_, _, cols) | SComplexMatrix (_, cols) -> [cols] in
  match constrain with
  | Transformation.CholeskyCorr | Correlation | Covariance -> square_dims st
  | _ -> SizedType.get_dims st

(* Read and constrain a parameter of a non-tuple type. *)
let param_read loc constrain (st : expr SizedType.t) : expr =
  let type_ = SizedType.to_unsized st in
  { pattern=
      FunApp
        ( CompilerInternal
            (FnReadParam
               { constrain
               ; dims= read_constrain_dims constrain st
               ; mem_pattern= SizedType.get_mem_pattern st })
        , [] )
  ; meta=
      Expr.Typed.Meta.create ~loc ~type_
        ~adlevel:(UnsizedType.fill_adtype_for_type AutoDiffable type_)
        () }

(* The transformation of each leaf of a tuple parameter, depth first. An
   array of tuples has one transformation for all its elements. *)
let rec leaf_transforms (st : expr SizedType.t) trans =
  match st with
  | SArray (inner, _) when SizedType.contains_tuple st ->
      leaf_transforms inner trans
  | STuple parts ->
      List.concat_map
        (fun (part, trans) -> leaf_transforms part trans)
        (Utils.zip_subtypes_tuple_trans_exn parts trans)
  | _ -> [trans]

let data_var name (st : expr SizedType.t) loc : expr =
  let type_ = SizedType.to_unsized st in
  { pattern= Var name
  ; meta=
      { loc
      ; type_
      ; adlevel= UnsizedType.fill_adtype_for_type DataOnly type_ } }

(* Read a data variable by name. *)
let read_data name st loc : stmt =
  let var = data_var name st loc in
  Stmt.Helpers.internal_nrfunapp FnReadData
    [var; Expr.Helpers.variable "context__"; {var with pattern= Lit (Str, name)}]
    loc

(* [index var] for each element of an array of [depth] levels, in nested
   loops; [body] makes the statements for one element. *)
let for_each_element var array_dims body loc : stmt =
  Stmt.Helpers.mk_nested_for (List.rev array_dims)
    (fun loopvars ->
      { meta= Location_span.empty
      ; pattern=
          SList
            (body
               (List.fold_left Expr.Helpers.add_int_index var
                  (List.map (fun e -> Index.Single e) (List.rev loopvars)))) })
    loc

(* Write an output variable's leaves, constrained: a tuple a component at a
   time, and an array of arrays or of tuples an element at a time, in column
   major order. *)
let rec write_output (var : expr) (st : expr SizedType.t) : stmt list =
  match st with
  | STuple parts ->
      List.concat
        (List.mapi
           (fun k part -> write_output (Expr.Helpers.add_tuple_index var (k + 1)) part)
           parts)
  | _ when SizedType.is_recursive_container st ->
      let element, array_dims = SizedType.get_scalar_and_dims st in
      [ for_each_element var array_dims
          (fun element_var -> write_output element_var element)
          Location_span.empty ]
  | _ ->
      [ Stmt.Helpers.internal_nrfunapp
          (FnWriteParam {unconstrain_opt= None; var})
          [] Location_span.empty ]

(* Write a parameter's leaves, unconstrained by its transformation. *)
let rec write_unconstrained (var : expr) (st : expr SizedType.t) trans :
    stmt list =
  match (st, trans) with
  | STuple parts, Transformation.TupleTransformation transforms ->
      List.concat
        (List.map2
           (fun trans (k, part) ->
             write_unconstrained (Expr.Helpers.add_tuple_index var (k + 1)) part
               trans)
           transforms
           (List.mapi (fun k part -> (k, part)) parts))
  | SArray _, TupleTransformation _ ->
      let element, array_dims = SizedType.get_array_dims st in
      [ for_each_element var array_dims
          (fun element_var -> write_unconstrained element_var element trans)
          Location_span.empty ]
  | _ ->
      [ Stmt.Helpers.internal_nrfunapp
          (FnWriteParam {unconstrain_opt= Some trans; var})
          [] Location_span.empty ]

module String_map = Map.Make (String)

(* A map from each name in [pairs] to its value. If a name appears twice, the
   first value wins, as in List.assoc. A model can declare thousands of
   variables, so a lookup per declaration must not scan a list. *)
let map_of_pairs pairs =
  List.fold_left
    (fun map (name, value) ->
      if String_map.mem name map then map else String_map.add name value map)
    String_map.empty pairs

(* Give each parameter's declaration in [stmts] its read. A tuple parameter
   is left without one: Stanli_tuples reads each of its leaves. *)
let add_param_reads params (stmts : stmt list) =
  let params = map_of_pairs params in
  List.map
    (fun (s : stmt) ->
      match s.pattern with
      | Decl ({decl_id; _} as decl) -> (
          match String_map.find_opt decl_id params with
          | Some (loc, (out : _ Program.outvar))
            when not (SizedType.contains_tuple out.out_constrained_st) ->
              { s with
                pattern=
                  Decl
                    { decl with
                      initialize=
                        Assign
                          (param_read loc out.out_trans out.out_constrained_st)
                    } }
          | _ -> s)
      | _ -> s)
    stmts

(* Read each data variable after its declaration. *)
let add_data_reads inputs (stmts : stmt list) =
  let inputs = map_of_pairs inputs in
  List.concat_map
    (fun (s : stmt) ->
      match s.pattern with
      | Decl {decl_id; _} -> (
          match String_map.find_opt decl_id inputs with
          | Some (loc, st) -> [s; read_data decl_id st loc]
          | None -> [s])
      | _ -> [s])
    stmts

(* write_array writes the parameters before the frontend's guard that starts
   the transformed parameters, the transformed parameters before the guard
   that starts the generated quantities, and the generated quantities last.
   The guards stay: they are the only marks of where each section starts that
   survive the optimizer. *)
let add_output_writes (outputs : (string * _ * _ Program.outvar) list)
    (stmts : stmt list) =
  let writes block =
    List.filter_map
      (fun (name, loc, (out : _ Program.outvar)) ->
        if out.out_block = block then
          Some
            { Stmt.meta= loc
            ; pattern=
                SList
                  (write_output
                     (data_var name out.out_constrained_st Location_span.empty)
                     out.out_constrained_st) }
        else None)
      outputs in
  let starts section s = Portable_mir.write_array_section s = Some section in
  let rec insert_before guard inserted = function
    | [] -> inserted
    | s :: rest when guard s -> inserted @ (s :: rest)
    | s :: rest -> s :: insert_before guard inserted rest in
  (stmts
  |> insert_before (starts `Transformed_parameters) (writes Parameters)
  |> insert_before (starts `Generated_quantities) (writes TransformedParameters)
  )
  @ writes GeneratedQuantities

(* transform_inits: read each parameter's constrained value from the initial
   values and write it unconstrained. *)
let transform_inits outputs : stmt list =
  List.concat_map
    (fun (name, loc, (out : _ Program.outvar)) ->
      let st = out.out_constrained_st in
      if out.out_block <> Parameters then []
      else
        { Stmt.pattern=
            Decl
              { decl_adtype=
                  UnsizedType.fill_adtype_for_type AutoDiffable
                    (SizedType.to_unsized st)
              ; decl_id= name
              ; decl_type= Sized st
              ; initialize= Default
              ; decl_annotations= out.out_annotations }
        ; meta= loc }
        :: read_data name st loc
        :: write_unconstrained (data_var name st Location_span.empty) st
             out.out_trans)
    outputs

(* Splice every SList into the list that holds it, at any depth, except a
   body that takes one statement. An else-if chain is walked with
   map_chain, which does not recurse along the chain. *)
let rec flatten_slists (stmts : stmt list) =
  let splice (s : stmt) = match s.pattern with SList l -> l | _ -> [s] in
  let rec flatten_stmt (s : stmt) =
    let pattern =
      match s.pattern with
      | IfElse (_, _, Some _) | Block [_] | SList [_] ->
          (Stmt.Pattern.map_chain
             ~view:(fun (s : stmt) -> s.pattern)
             ~node:Fun.id
             ~leaf:(fun s _ -> flatten_stmt s)
             ~block:(fun mapped -> Block (splice mapped))
             ~finish:(fun s pattern -> {s with pattern})
             Fun.id flatten_stmt s)
            .pattern
      | Block l -> Block (List.concat_map (fun s -> splice (flatten_stmt s)) l)
      | pattern -> Stmt.Pattern.map Fun.id flatten_stmt pattern in
    {s with pattern} in
  List.concat_map
    (fun (s : stmt) ->
      match s.pattern with SList l -> flatten_slists l | _ -> [s])
    stmts
  |> List.map flatten_stmt

let trans_prog (p : Program.Typed.t) : Program.Typed.t =
  let params =
    List.filter_map
      (fun (name, loc, (out : _ Program.outvar)) ->
        if out.out_block = Parameters then Some (name, (loc, out)) else None)
      p.output_vars in
  let inputs = List.map (fun (name, loc, st) -> (name, (loc, st))) p.input_vars in
  let p =
    { p with
      prepare_data= add_data_reads inputs p.prepare_data
    ; log_prob= add_param_reads params p.log_prob
    ; generate_quantities=
        add_output_writes p.output_vars
          (add_param_reads params p.generate_quantities)
    ; transform_inits= transform_inits p.output_vars
    ; reverse_mode_log_prob= []
    ; unconstrain_array= [] } in
  { p with
    prepare_data= flatten_slists p.prepare_data
  ; log_prob= flatten_slists p.log_prob
  ; generate_quantities= flatten_slists p.generate_quantities
  ; transform_inits= flatten_slists p.transform_inits }
