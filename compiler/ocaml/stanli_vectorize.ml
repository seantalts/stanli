open Std
open Middle

let is_scalar = function
  | UnsizedType.UInt | UReal -> true
  | _ -> false

let is_vectorized (fn : _ Program.fun_def) =
  List.exists fn.fdannotations ~f:(fun (a : Annotation.t) ->
      String.equal a.name "vectorize")

(* A density (_lpdf, _lpmf, _lupdf, _lupmf via Fun_kind.suffix, or _lcdf /
   _lccdf) sums its element calls; any other function broadcasts into the
   containers' shape. *)
let sums (fn : _ Program.fun_def) =
  match fn.fdsuffix with
  | Fun_kind.FnDist _ -> true
  | _ ->
      String.ends_with ~suffix:"_lcdf" fn.fdname
      || String.ends_with ~suffix:"_lccdf" fn.fdname

let elem_suffix (fn : _ Program.fun_def) =
  match fn.fdsuffix with
  | Fun_kind.FnDist (kind, _) -> Fun_kind.FnDist (kind, Unnormalized)
  | _ -> Fun_kind.FnPlain

let int_elements typ =
  match snd (Stanli_ir.strip_arrays 0 typ) with
  | UnsizedType.UInt -> true
  | _ -> false

let real_leaf = function
  | UnsizedType.UInt -> UnsizedType.UReal
  | leaf -> leaf

let one_dim_container typ =
  match Stanli_ir.strip_arrays 0 typ with
  | 1, (UnsizedType.UInt | UReal) -> true
  | 0, (UVector | URowVector) -> true
  | _ -> false

let valid_container_leaf = function
  | UnsizedType.UInt | UReal | UVector | URowVector | UMatrix -> true
  | _ -> false

let promoted_type typ =
  let depth, leaf = Stanli_ir.strip_arrays 0 typ in
  let rec wrap n t = if n = 0 then t else wrap (n - 1) (UnsizedType.UArray t) in
  wrap depth (real_leaf leaf)

let element_type = function
  | UnsizedType.UArray inner -> inner
  | UVector | URowVector -> UReal
  | UMatrix -> UReal
  | other -> other

let mk_meta ?(adlevel = UnsizedType.DataOnly) type_ =
  Expr.Typed.Meta.create ~type_ ~adlevel ~loc:Location_span.empty ()

let mk_var name type_ adlevel : Expr.Typed.t =
  {pattern= Var name; meta= mk_meta ~adlevel type_}

let mk_int i : Expr.Typed.t =
  {pattern= Lit (Int, Int.to_string i); meta= mk_meta UInt}

let mk_real r : Expr.Typed.t =
  {pattern= Lit (Real, r); meta= mk_meta UReal}

let mk_str s : Expr.Typed.t =
  {pattern= Lit (Str, s); meta= mk_meta UReal}

let mk_stanlib name args type_ adlevel : Expr.Typed.t =
  {pattern= FunApp (StanLib (name, FnPlain), args); meta= mk_meta ~adlevel type_}

let mk_op op args type_ adlevel : Expr.Typed.t =
  {pattern= FunApp (Operator op, args); meta= mk_meta ~adlevel type_}

let mk_indexed (base : Expr.Typed.t) indices type_ : Expr.Typed.t =
  { pattern= Indexed (base, List.map indices ~f:(fun i -> Index.Single i))
  ; meta= mk_meta ~adlevel:base.meta.adlevel type_ }

let mk_stmt pattern : Stmt.Located.t =
  {pattern; meta= Location_span.empty}

let mk_fatal parts : Stmt.Located.t =
  mk_stmt (NRFunApp (CompilerInternal FnFatalError, parts))

let mk_check_equal a b parts : Stmt.Located.t =
  mk_stmt
    (IfElse
       ( mk_op NEquals [a; b] UInt DataOnly
       , mk_stmt (Block [mk_fatal parts])
       , None ))

let mk_for loopvar upper body : Stmt.Located.t =
  mk_stmt (For {loopvar; lower= mk_int 1; upper; body= mk_stmt (Block body)})

let mk_assign lhs indices (rhs : Expr.Typed.t) : Stmt.Located.t =
  mk_stmt
    (Assignment
       ( (LVariable lhs, List.map indices ~f:(fun i -> Index.Single i))
       , rhs.meta.type_
       , rhs ))

let extents (x : Expr.Typed.t) : (string * Expr.Typed.t) list =
  match x.meta.type_ with
  | UArray _ -> [("size", mk_stanlib "size" [x] UInt DataOnly)]
  | UMatrix ->
      [ ("rows", mk_stanlib "rows" [x] UInt DataOnly)
      ; ("columns", mk_stanlib "cols" [x] UInt DataOnly) ]
  | URowVector -> [("size", mk_stanlib "cols" [x] UInt DataOnly)]
  | _ -> [("size", mk_stanlib "rows" [x] UInt DataOnly)]

let rec peel_inline (e : Expr.Typed.t) =
  match e.pattern with
  | Var _ | Lit ((Int | Real), _) -> true
  | Promotion (inner, _, _) -> peel_inline inner
  | _ -> false

let promote_to (target_ty : UnsizedType.t) (e : Expr.Typed.t) : Expr.Typed.t =
  if UnsizedType.equal e.meta.type_ target_ty then e
  else
    { pattern= Promotion (e, target_ty, e.meta.adlevel)
    ; meta= {e.meta with type_= target_ty} }

let nth_exn l k = Stdlib.List.nth l k

let find_first_true l =
  let rec go i = function
    | [] -> assert false
    | true :: _ -> i
    | false :: rest -> go (i + 1) rest in
  go 0 l

let type_key (types : UnsizedType.t list) =
  Stdlib.String.concat ","
    (List.map types ~f:(fun t ->
         let d, leaf = Stanli_ir.strip_arrays 0 t in
         let l =
           match leaf with
           | UInt -> "i"
           | UReal -> "r"
           | UVector -> "v"
           | URowVector -> "rv"
           | UMatrix -> "m"
           | _ -> "x" in
         Int.to_string d ^ ":" ^ l))

let data_adtype = function
  | UnsizedType.DataOnly -> UnsizedType.DataOnly
  | _ -> AutoDiffable

type state =
  { scalars: (string, Stmt.Located.t Program.fun_def) Stdlib.Hashtbl.t
  ; made: (string, unit) Stdlib.Hashtbl.t
  ; mutable added: Stmt.Located.t Program.fun_def list
  ; mutable next: int }

let fresh st prefix =
  let id = st.next in
  st.next <- id + 1;
  prefix ^ Int.to_string id ^ "__"

let arg_name (f : _ Program.fun_def) k =
  let _, name, _ = nth_exn f.fdargs k in
  name

let arg_type (f : _ Program.fun_def) k =
  let _, _, ty = nth_exn f.fdargs k in
  ty

let arg_ad (f : _ Program.fun_def) k =
  let ad, _, _ = nth_exn f.fdargs k in
  ad

let size_checks (f : _ Program.fun_def)
    (all : (string * Expr.Typed.t) list list) (container : bool list)
    (first : int) ~(density : bool) : Stmt.Located.t list =
  let first_ext = nth_exn all first in
  let a = arg_name f first in
  let checks = ref [] in
  List.iteri all ~f:(fun k ext ->
      if k > first && nth_exn container k then (
        let b = arg_name f k in
        List.iteri ext ~f:(fun d (_, eb) ->
            match Stdlib.List.nth_opt first_ext d with
            | None -> ()
            | Some (what, ea) ->
                let parts =
                  if density then
                    [ mk_str (f.fdname ^ ": " ^ a ^ " has size = ")
                    ; ea
                    ; mk_str (", but " ^ b ^ " has size ")
                    ; eb
                    ; mk_str "; and they must be the same size." ]
                  else
                    [ mk_str (f.fdname ^ ": " ^ what ^ " of " ^ a ^ " (")
                    ; ea
                    ; mk_str (") and " ^ what ^ " of " ^ b ^ " (")
                    ; eb
                    ; mk_str ") must match in size" ] in
                checks := mk_check_equal ea eb parts :: !checks))) ;
  List.rev !checks

let validate_call_types (f : Stmt.Located.t Program.fun_def)
    (types : UnsizedType.t list) : bool =
  if List.length types <> List.length f.fdargs then
    raise
      (Stanli_ir.Not_supported
         ("mir: a call of " ^ f.fdname ^ " with the wrong number of arguments"));
  let any_container = ref false in
  List.iteri types ~f:(fun k ty ->
      if not (is_scalar ty) then (
        any_container := true;
        if UnsizedType.equal (arg_type f k) UInt && not (int_elements ty) then
          raise
            (Stanli_ir.Not_supported
               ("mir: a call of " ^ f.fdname
              ^ " passes reals to its int argument " ^ arg_name f k))));
  if !any_container then (
    let is_sum = sums f in
    let shape = ref None in
    List.iter types ~f:(fun ty ->
        if not (is_scalar ty) then (
          let d, leaf = Stanli_ir.strip_arrays 0 ty in
          if not (valid_container_leaf leaf) then
            raise
              (Stanli_ir.Not_supported
                 ("mir: a call of @vectorize function " ^ f.fdname
                ^ " with containers that it does not take"));
          if is_sum && not (one_dim_container ty) then
            raise
              (Stanli_ir.Not_supported
                 ("mir: a call of @vectorize function " ^ f.fdname
                ^ " with containers that it does not take"));
          (match !shape with
          | None -> shape := Some (d, real_leaf leaf)
          | Some (sd, sl) ->
              if (not is_sum) && (sd <> d || not (UnsizedType.equal sl (real_leaf leaf))) then
                raise
                  (Stanli_ir.Not_supported
                     ("mir: a call of @vectorize function " ^ f.fdname
                    ^ " with containers that it does not take")))))) ;
  !any_container

let rec ensure_wrapper (st : state) (f : Stmt.Located.t Program.fun_def)
    (types : UnsizedType.t list) =
  if validate_call_types f types then (
    let is_sum = sums f in
    let key = f.fdname ^ "(" ^ type_key types ^ ")" in
    if not (Stdlib.Hashtbl.mem st.made key) then (
      Stdlib.Hashtbl.add st.made key ();
      let fdargs =
        List.mapi types ~f:(fun k ty ->
            let ad =
              UnsizedType.fill_adtype_for_type (arg_ad f k) ty in
            (ad, arg_name f k, ty)) in
      let formals =
        List.map fdargs ~f:(fun (ad, name, ty) -> mk_var name ty ad) in
      let container = List.map types ~f:(fun ty -> not (is_scalar ty)) in
      let first = find_first_true container in
      let fdrt, body =
        if is_sum then sum_body st f formals container first
        else broadcast_body st f formals container first in
      let w : Stmt.Located.t Program.fun_def =
        { fdrt= ReturnType fdrt
        ; fdname= f.fdname
        ; fdsuffix= f.fdsuffix
        ; fdargs
        ; fdannotations= []
        ; fdbody= Some (mk_stmt (Block body))
        ; fdloc= f.fdloc } in
      st.added <- w :: st.added))

and element_call (st : state) (f : Stmt.Located.t Program.fun_def)
    (formals : Expr.Typed.t list) (container : bool list)
    (at : Expr.Typed.t list) ~(sum : bool)
    ?(direct : Expr.Typed.t option list option) () : Expr.Typed.t =
  let args =
    List.mapi formals ~f:(fun k (formal : Expr.Typed.t) ->
        let elem : Expr.Typed.t =
          let direct_k =
            match direct with Some dirs -> nth_exn dirs k | None -> None in
          match direct_k with
          | Some e -> e
          | None ->
              if nth_exn container k then
                let ev =
                  List.fold_left at ~init:formal.meta.type_
                    ~f:(fun acc _ -> element_type acc) in
                mk_indexed formal at ev
              else formal in
        if
          is_scalar elem.meta.type_
          && UnsizedType.equal elem.meta.type_ UInt
          && UnsizedType.equal (arg_type f k) UReal
        then promote_to UReal elem
        else elem) in
  let types = List.map args ~f:(fun (a : Expr.Typed.t) -> a.meta.type_) in
  let adlevel =
    if
      List.for_all args ~f:(fun (a : Expr.Typed.t) ->
          UnsizedType.equal_autodifftype (data_adtype a.meta.adlevel) DataOnly)
    then UnsizedType.DataOnly
    else AutoDiffable in
  let res_type =
    match Stdlib.List.find_opt (fun t -> not (is_scalar t)) types with
    | None -> UnsizedType.UReal
    | Some cty ->
        ensure_wrapper st f types;
        promoted_type cty in
  let suffix =
    if sum then elem_suffix f else Fun_kind.FnPlain in
  { pattern= FunApp (UserDefined (f.fdname, suffix), args)
  ; meta= mk_meta ~adlevel res_type }

and sum_body (st : state) (f : Stmt.Located.t Program.fun_def)
    (formals : Expr.Typed.t list) (container : bool list) (first : int) =
  let all_ext =
    List.mapi formals ~f:(fun k a ->
        if nth_exn container k then extents a else []) in
  let checks = size_checks f all_ext container first ~density:true in
  let decl_acc =
    mk_stmt
      (Decl
         { decl_adtype= AutoDiffable
         ; decl_id= "acc__"
         ; decl_type= Sized SReal
         ; initialize= Assign (mk_real "0.0")
         ; decl_annotations= [] }) in
  let n = mk_var "n__" UInt DataOnly in
  let term = element_call st f formals container [n] ~sum:true () in
  let acc_var = mk_var "acc__" UReal AutoDiffable in
  let plus = mk_op Plus [acc_var; term] UReal AutoDiffable in
  let upper = snd (Stdlib.List.hd (nth_exn all_ext first)) in
  let loop = mk_for "n__" upper [mk_assign "acc__" [] plus] in
  let ret = mk_stmt (Return (Some acc_var)) in
  (UnsizedType.UReal, checks @ [decl_acc; loop; ret])

and broadcast_body (st : state) (f : Stmt.Located.t Program.fun_def)
    (formals : Expr.Typed.t list) (container : bool list) (first : int) =
  let first_arg = nth_exn formals first in
  let rv = promoted_type first_arg.meta.type_ in
  let all_ext =
    List.mapi formals ~f:(fun k a ->
        if nth_exn container k then extents a else []) in
  let checks = size_checks f all_ext container first ~density:false in
  let decl_r =
    mk_stmt
      (Decl
         { decl_adtype= AutoDiffable
         ; decl_id= "r__"
         ; decl_type= Unsized rv
         ; initialize= Uninit
         ; decl_annotations= [] }) in
  let init_expr = promote_to rv first_arg in
  let assign_r = mk_assign "r__" [] init_expr in
  let ext = nth_exn all_ext first in
  let i = mk_var "i__" UInt DataOnly in
  let loop =
    match rv with
    | UMatrix ->
        let j = mk_var "j__" UInt DataOnly in
        let rhs = element_call st f formals container [i; j] ~sum:false () in
        let inner = [mk_assign "r__" [i; j] rhs] in
        let outer = [mk_for "i__" (snd (nth_exn ext 0)) inner] in
        mk_for "j__" (snd (nth_exn ext 1)) outer
    | _ ->
        let rhs = element_call st f formals container [i] ~sum:false () in
        mk_for "i__" (snd (nth_exn ext 0)) [mk_assign "r__" [i] rhs] in
  let r_var = mk_var "r__" rv AutoDiffable in
  (rv, checks @ [decl_r; assign_r; loop; mk_stmt (Return (Some r_var))])

let rec visit_expr (st : state) (e : Expr.Typed.t) =
  Expr.Pattern.fold (fun () child -> visit_expr st child) () e.pattern;
  match e.pattern with
  | FunApp (UserDefined (name, _), args) -> (
      match Stdlib.Hashtbl.find_opt st.scalars name with
      | Some f ->
          ensure_wrapper st f
            (List.map args ~f:(fun (a : Expr.Typed.t) -> a.meta.type_))
      | None -> ())
  | _ -> ()

let rewrite_target (st : state) (e : Expr.Typed.t) : Stmt.Located.t option =
  match e.pattern with
  | FunApp (UserDefined (name, call_suffix), raw_args) -> (
      match Stdlib.Hashtbl.find_opt st.scalars name with
      | Some f when sums f ->
          let types =
            List.map raw_args ~f:(fun (a : Expr.Typed.t) -> a.meta.type_) in
          if List.for_all types ~f:is_scalar then None
          else (
            ignore (validate_call_types f types);
            let stmts = ref [] in
            let args = ref [] in
            let container = ref [] in
            let exts = ref [] in
            let gathered = ref [] in
            let first = ref None in
            List.iteri raw_args ~f:(fun k (a : Expr.Typed.t) ->
                let is_c = not (is_scalar a.meta.type_) in
                container := is_c :: !container;
                if is_c && Option.is_none !first then first := Some k;
                if peel_inline a then (
                  args := a :: !args;
                  exts := (if is_c then extents a else []) :: !exts)
                else
                  match a.pattern with
                  | Indexed
                      ( ({pattern= Var _; _} as base)
                      , [Index.MultiIndex ({pattern= Var _; _} as idx)] ) ->
                      exts :=
                        [("size", mk_stanlib "size" [idx] UInt DataOnly)]
                        :: !exts;
                      gathered := (k, base, idx) :: !gathered;
                      args := a :: !args
                  | _ ->
                      let local = fresh st "vectorize_arg_" in
                      let decl =
                        mk_stmt
                          (Decl
                             { decl_adtype=
                                 UnsizedType.fill_adtype_for_type
                                   (data_adtype a.meta.adlevel) a.meta.type_
                             ; decl_id= local
                             ; decl_type= Unsized a.meta.type_
                             ; initialize= Uninit
                             ; decl_annotations= [] }) in
                      let assign = mk_assign local [] a in
                      stmts := assign :: decl :: !stmts;
                      let v = mk_var local a.meta.type_ a.meta.adlevel in
                      args := v :: !args;
                      exts := (if is_c then extents v else []) :: !exts);
            let args = List.rev !args in
            let container = List.rev !container in
            let exts = List.rev !exts in
            let first =
              match !first with Some k -> k | None -> assert false in
            let checks = size_checks f exts container first ~density:true in
            let n_name = fresh st "n_" in
            let n = mk_var n_name UInt DataOnly in
            let direct_arr = Stdlib.Array.make (List.length raw_args) None in
            List.iter !gathered ~f:(fun (k, (base : Expr.Typed.t), idx) ->
                let at = mk_indexed idx [n] UInt in
                direct_arr.(k) <-
                  Some (mk_indexed base [at] (element_type base.meta.type_)));
            let term =
              element_call st f args container [n] ~sum:true
                ~direct:(Stdlib.Array.to_list direct_arr) () in
            (* Preserve caller's propto flag (_lpdf vs _lupdf). *)
            let term =
              match term.pattern with
              | FunApp (UserDefined (tn, _), targs) ->
                  let suffix =
                    match call_suffix with
                    | Fun_kind.FnDist _ -> call_suffix
                    | _ -> elem_suffix f in
                  {term with pattern= FunApp (UserDefined (tn, suffix), targs)}
              | _ -> term in
            let upper = snd (Stdlib.List.hd (nth_exn exts first)) in
            let loop = mk_for n_name upper [mk_stmt (TargetPE term)] in
            Some (mk_stmt (Block (List.rev !stmts @ checks @ [loop]))))
      | _ -> None)
  | _ -> None

let rec rewrite_stmt (st : state) (s : Stmt.Located.t) : Stmt.Located.t =
  match s.pattern with
  | TargetPE e -> (
      match rewrite_target st e with
      | Some block -> block
      | None -> s)
  | IfElse (_, _, Some _) | Block [_] | SList [_] ->
      Stmt.Pattern.map_chain
        ~view:(fun (s : Stmt.Located.t) -> s.pattern)
        ~node:Fun.id
        ~leaf:(fun s _ -> rewrite_stmt st s)
        ~finish:(fun s pattern -> {s with pattern})
        Fun.id (rewrite_stmt st) s
  | pattern ->
      {s with pattern= Stmt.Pattern.map Fun.id (rewrite_stmt st) pattern}

(* Walk statements with an explicit worklist so deep else-if chains stay
   O(1) call-stack depth (matching [Stanli_pipeline.referenced_stmt]). *)
let visit_stmt (st : state) (stmt : Stmt.Located.t) =
  let rec walk = function
    | [] -> ()
    | (s : Stmt.Located.t) :: rest ->
        let children =
          Stmt.Pattern.fold
            (fun children e ->
              visit_expr st e;
              children)
            (fun children child -> child :: children)
            [] s.pattern in
        walk (List.rev_append children rest) in
  walk [stmt]

let expand (prog : Program.Typed.t) : Program.Typed.t =
  let scalars = Stdlib.Hashtbl.create 8 in
  List.iter prog.functions_block ~f:(fun (fn : _ Program.fun_def) ->
      if is_vectorized fn then (
        List.iter fn.fdargs ~f:(fun (_, _, ty) ->
            if not (is_scalar ty) then
              raise
                (Stanli_ir.Not_supported
                   ("mir: @vectorize function " ^ fn.fdname
                  ^ " takes an argument that is not a scalar")));
        if Stdlib.Hashtbl.mem scalars fn.fdname then
          raise
            (Stanli_ir.Not_supported
               ("mir: @vectorize function " ^ fn.fdname
              ^ " has more than one definition"));
        Stdlib.Hashtbl.add scalars fn.fdname fn));
  if Stdlib.Hashtbl.length scalars = 0 then prog
  else (
    let st = {scalars; made= Stdlib.Hashtbl.create 8; added= []; next= 0} in
    let log_prob = List.map prog.log_prob ~f:(rewrite_stmt st) in
    let functions_block =
      List.map prog.functions_block ~f:(fun (fn : _ Program.fun_def) ->
          {fn with fdbody= Option.map fn.fdbody ~f:(rewrite_stmt st)}) in
    let prog = {prog with log_prob; functions_block} in
    List.iter prog.input_vars ~f:(fun (_, _, sized) ->
        SizedType.fold (fun () e -> visit_expr st e) () sized);
    List.iter
      [ prog.prepare_data
      ; prog.log_prob
      ; prog.generate_quantities
      ; prog.transform_inits ]
      ~f:(List.iter ~f:(visit_stmt st));
    List.iter prog.functions_block ~f:(fun (fn : _ Program.fun_def) ->
        Option.iter fn.fdbody ~f:(visit_stmt st));
    {prog with functions_block= prog.functions_block @ List.rev st.added})
