open Middle

let compile ?(passes = Stanli_pipeline.Shipping) ?(model_only = false)
    ?(cache_signatures = true) code =
  match
    Stanli_pipeline.compile_mir ~passes ~model_only ~cache_signatures
      ~model_name:"pass_selection_test" code
  with
  | {result= Ok mir; _} -> mir
  | {result= Error _; _} -> failwith "Stan source did not compile"

let passes vectorize_loops =
  Stanli_pipeline.Only {Stanli_pipeline.production_settings with vectorize_loops}

let compile_portable code =
  match
    Stanli_pipeline.compile_portable ~model_name:"pass_selection_test" code
  with
  | {result= Ok encoded; _} -> encoded
  | {result= Error _; _} -> failwith "Stan source did not compile"

(* The MIR before the tuple split and the optimizer. *)
let lower code =
  match Stanli_pipeline.lower_mir ~model_name:"pass_selection_test" code with
  | {result= Ok mir; _} -> mir
  | {result= Error _; _} -> failwith "Stan source did not compile"

let encode mir = Portable_mir.encode (Stanli_ir.of_mir mir)

let compile_result ~passes code =
  Stanli_pipeline.compile_mir ~passes
    ~model_name:"pass_selection_test" code

let compile_o0 code =
  match
    Stanli_pipeline.compile_mir ~passes:Stanli_pipeline.No_passes
      ~model_name:"pass_selection_test" code
  with
  | {result= Ok mir; _} -> mir
  | {result= Error _; _} -> failwith "Stan source did not compile at O0"

(* stanc3's optimizer run in one piece over the split, unoptimized MIR. *)
let optimize_o0 ~settings code =
  Analysis_and_optimization.Optimize.optimization_suite ~settings
    (compile_o0 code)

let rec count_for_stmt (stmt : Stmt.Located.t) =
  let current = match stmt.pattern with Stmt.Pattern.For _ -> 1 | _ -> 0 in
  Stmt.Pattern.fold
    (fun count (_ : Expr.Typed.t) -> count)
    (fun count child -> count + count_for_stmt child)
    current stmt.pattern

let count_log_prob_fors mir =
  List.fold_left
    (fun count stmt -> count + count_for_stmt stmt)
    0 mir.Program.log_prob

let rec has_vector_density_stmt (stmt : Stmt.Located.t) =
  let current =
    match stmt.pattern with
    | Stmt.Pattern.TargetPE
        { Expr.pattern=
            Expr.Pattern.FunApp
              ( Fun_kind.StanLib (_, Fun_kind.FnDist _)
              , {Expr.meta= {Expr.Typed.Meta.type_= UnsizedType.UVector; _}; _}
                :: _ )
        ; _ } ->
        true
    | _ -> false in
  current
  || Stmt.Pattern.fold
       (fun found (_ : Expr.Typed.t) -> found)
       (fun found child -> found || has_vector_density_stmt child)
       false stmt.pattern

let log_prob_has_vector_density mir =
  List.exists has_vector_density_stmt mir.Program.log_prob

let require condition message = if not condition then failwith message

let has_call name mir =
  let rec expr (e : Expr.Typed.t) =
    (match e.pattern with
     | Expr.Pattern.FunApp (Fun_kind.StanLib (called, _), _) ->
         String.equal called name
     | _ -> false)
    || Expr.Pattern.fold (fun found e -> found || expr e) false e.pattern in
  let rec stmt (s : Stmt.Located.t) =
    Stmt.Pattern.fold (fun found e -> found || expr e)
      (fun found s -> found || stmt s) false s.pattern in
  List.exists stmt mir.Program.log_prob

let arithmetic_preservation_test () =
  let implicit = compile {|
    parameters { real x; real y; real z; }
    model { target += x * y + z; }
  |} in
  let explicit = compile {|
    parameters { real x; real y; real z; }
    model { target += fma(x, y, z); }
  |} in
  require (not (has_call "fma" implicit))
    "ordinary multiplication and addition acquired fused rounding";
  require (has_call "fma" explicit)
    "an explicit fused operation lost its source semantics"

let matching_loop =
  {|
    data {
      int<lower=0> N;
      vector[N] y;
    }
    parameters {
      real mu;
      real<lower=0> sigma;
    }
    model {
      for (n in 1:N) {
        y[n] ~ normal(mu, sigma);
      }
    }
  |}

let side_effect_loop =
  {|
    functions {
      real bump_lp(real x) {
        target += x;
        return x;
      }
    }
    data {
      int<lower=0> N;
      vector[N] y;
    }
    parameters {
      real<lower=0> sigma;
    }
    model {
      for (n in 1:N) {
        target += normal_lpdf(y[n] | bump_lp(sigma), sigma);
      }
    }
  |}

let o1_equivalence_models =
  [ ( "ordinary"
    , {|
        data { int<lower=0> N; vector[N] y; }
        parameters { real mu; real<lower=0> sigma; }
        model { y ~ normal(mu, sigma); }
      |} )
  ; ( "nested UDF"
    , {|
        functions {
          real inner(real x) { return square(x); }
          real outer(real x) { return inner(x) + 1; }
        }
        parameters { real x; }
        model { target += outer(x); }
      |} )
  ; ( "folded binary64"
    , {|
        parameters { real x; }
        model { target += x + (0.1 + 0.2); }
      |} )
  ; ( "checked int32 overflow"
    , {|
        transformed data {
          int x = 50000 * 50000;
          int y = (50000 * 50000) / 50000;
        }
      |} )
  ; ( "Unicode"
    , {|
        transformed data { print("pi π, snowman ☃, wave 👋"); }
        parameters { real x; }
        model { x ~ std_normal(); }
      |} )
  ; ( "generated quantities"
    , {|
        parameters { real x; }
        model { x ~ std_normal(); }
        generated quantities {
          real twice_x = 2 * x;
          real y = normal_rng(x, 1);
        }
      |} )
  ; ("matching loop", matching_loop) ]

(* Calls to [name] in an expression or statement, each with whether it sits
   in a loop body or a conditional branch rather than running
   unconditionally. *)
let calls_of name stmts =
  let found = ref [] in
  let rec expr guarded (e : Expr.Typed.t) =
    (match e.pattern with
    | FunApp (Fun_kind.UserDefined (called, _), _) when String.equal called name ->
        found := guarded :: !found
    | _ -> ());
    Expr.Pattern.fold (fun () e -> expr guarded e) () e.pattern in
  let rec stmt guarded (s : Stmt.Located.t) =
    match s.pattern with
    | While (cond, body) -> expr guarded cond; stmt true body
    | IfElse (cond, a, b) -> expr guarded cond; stmt true a; Option.iter (stmt true) b
    | _ -> Stmt.Pattern.fold (fun () e -> expr guarded e) (fun () s -> stmt guarded s) () s.pattern in
  List.iter (stmt false) stmts;
  List.rev !found

(* What may remain of tuples after Stanli_tuples: a flat tuple temporary
   assigned a call and read through projections, a flat tuple return, and an
   array of tuples printed whole. *)
let check_tuple_boundaries (mir : Program.Typed.t) =
  let open UnsizedType in
  let flat = function
    | UTuple parts ->
        List.length parts >= 2
        && List.for_all (fun t -> not (contains_tuple t)) parts
    | _ -> false in
  let temporaries = Hashtbl.create 8 in
  let fail what = failwith ("tuple left outside a boundary form: " ^ what) in
  let rec expr (e : Expr.Typed.t) =
    match e.pattern with
    | TupleProjection ({pattern= Var tmp; _}, _) when Hashtbl.mem temporaries tmp -> ()
    | _ ->
        if contains_tuple e.meta.type_ then fail (Fmt.str "%a" Expr.Typed.pp e);
        Expr.Pattern.fold (fun () e -> expr e) () e.pattern in
  let printed (e : Expr.Typed.t) =
    match (e.pattern, e.meta.type_) with
    | FunApp (CompilerInternal FnMakeTuple, parts), UArray _ -> List.iter expr parts
    | _ -> expr e in
  let rec stmt (s : Stmt.Located.t) =
    match s.pattern with
    | Decl {decl_id; decl_type; _} when contains_tuple (Type.to_unsized decl_type) ->
        if not (flat (Type.to_unsized decl_type)) then fail decl_id;
        Hashtbl.replace temporaries decl_id ()
    | Assignment ((LVariable tmp, []), _, {pattern= FunApp ((UserDefined _ | StanLib _), args); meta})
      when contains_tuple meta.type_ ->
        if not (Hashtbl.mem temporaries tmp && flat meta.type_) then fail tmp;
        List.iter expr args
    | Return (Some {pattern= FunApp (CompilerInternal FnMakeTuple, parts); meta})
      when flat meta.type_ ->
        List.iter expr parts
    | NRFunApp (CompilerInternal (FnPrint | FnReject | FnFatalError), args) ->
        List.iter printed args
    | Assignment ((LTupleProjection _, _), _, _) -> fail "tuple projection assignment"
    | _ -> Stmt.Pattern.fold (fun () e -> expr e) (fun () s -> stmt s) () s.pattern in
  List.iter
    (fun (fn : Stmt.Located.t Program.fun_def) ->
      List.iter (fun (_, name, t) -> if contains_tuple t then fail name) fn.fdargs;
      (match fn.fdrt with
      | ReturnType t when contains_tuple t && not (flat t) -> fail fn.fdname
      | _ -> ());
      Option.iter stmt fn.fdbody)
    mir.functions_block;
  List.iter (List.iter stmt)
    [ mir.prepare_data; mir.log_prob; mir.reverse_mode_log_prob
    ; mir.generate_quantities; mir.transform_inits; mir.unconstrain_array ]

let tuple_tests () =
  let effect_once = {|
    functions {
      real pair_sum(tuple(real, real) t) { return t.1 + t.2; }
      tuple(real, real) draw_pair_rng(real mu) {
        print("draw_pair_rng ", mu);
        return (normal_rng(mu, 1), 1.0);
      }
    }
    transformed data { real td = pair_sum(draw_pair_rng(0.5)); }
    parameters { real mu; }
    model { mu ~ normal(0, 1); }
    generated quantities {
      real y = pair_sum(draw_pair_rng(mu));
      tuple(real, real) both = draw_pair_rng(mu);
      real first = draw_pair_rng(mu).1;
    }
  |} in
  List.iter
    (fun (label, mir) ->
      check_tuple_boundaries mir;
      require (List.length (calls_of "draw_pair_rng" mir.Program.prepare_data) = 1)
        (label ^ ": a tuple call in transformed data did not run exactly once");
      require (List.length (calls_of "draw_pair_rng" mir.generate_quantities) = 3)
        (label ^ ": a generated-quantities tuple call was duplicated or lost"))
    [("O1", compile effect_once); ("O0", compile_o0 effect_once)];
  let guarded = {|
    functions {
      tuple(real, int) advance(real x) { return (x - 1, x > 0); }
    }
    parameters { real mu; }
    model { mu ~ normal(0, 1); }
    generated quantities {
      real x = 3;
      int n = 0;
      while (advance(x).2 && n < 10) {
        n += 1;
        x = advance(x).1;
        if (n == 2) continue;
      }
      int a = (n > 3) && advance(x).2;
      int b = (n > 3) || advance(x).2;
      real c = n > 3 ? advance(x).1 : 0;
    }
  |} in
  List.iter
    (fun (label, mir) ->
      check_tuple_boundaries mir;
      let calls = calls_of "advance" mir.Program.generate_quantities in
      require (List.length calls = 5) (label ^ ": a guarded tuple call was duplicated or lost");
      require (List.for_all Fun.id calls)
        (label ^ ": a tuple call in a while condition, a right operand or a \
                  ternary branch runs unconditionally"))
    [("O1", compile guarded); ("O0", compile_o0 guarded)];
  (* Splitting runs before pruning, so dropping an unused function must not
     renumber the temporaries of the code that remains. *)
  let stability = {|
    functions {
      tuple(real, real) pair(real x) { return (x, x + 1); }
      tuple(real, real) unused(real x) { return pair(x); }
    }
    data { tuple(real, array[2] int) d; }
    parameters { real mu; }
    model { mu ~ normal(pair(mu).2 + d.1, 1); }
    generated quantities {
      real y = pair(mu).1;
      tuple(real, real) z = pair(mu);
    }
  |} in
  let pruned = compile ~model_only:true stability in
  let unpruned = compile stability in
  require (not (List.exists (fun fn -> String.equal fn.Program.fdname "unused") pruned.functions_block))
    "the unused tuple function survived pruning";
  let projected =
    {unpruned with functions_block=
       List.filter
         (fun fn -> List.exists (fun kept -> String.equal kept.Program.fdname fn.Program.fdname)
                      pruned.functions_block)
         unpruned.functions_block} in
  require (String.equal (encode pruned) (encode projected))
    "pruning renamed a tuple temporary or changed a split procedure"

let () =
  let builtin_sets = Lazy.force Stan_math_signatures.lazy_signatures_alist in
  let materialized () =
    List.fold_left (fun n (_, entries) -> n + if Lazy.is_val entries then 1 else 0)
      0 builtin_sets in
  require (List.length builtin_sets > 500) "missing built-in signature names";
  require (materialized () = 0) "built-in registry eagerly materialized overloads";
  ignore (compile "parameters { real x; } model { x ~ normal(0, 1); }");
  require (materialized () > 0 && materialized () < List.length builtin_sets / 2)
    "simple compilation forced unrelated built-in overloads";
  arithmetic_preservation_test ();
  tuple_tests ();
  List.iter (fun code ->
      match (Stanli_pipeline.compile_mir ~model_name:"undefined" code).result with
      | Error (Stanli_pipeline.Frontend_error _) -> ()
      | _ -> failwith "undefined user function escaped the lazy environment scan")
    [ "functions { real f(real x); } model {}"
    ; "functions { real f(real x); real f(real x, real y) { return x+y; } } model {}" ];
  let module S = Frontend.SignatureMismatch in
  let open UnsizedType in
  let signatures =
    [ ("normal_lpdf", [(AutoDiffable, UReal); (DataOnly, UReal); (DataOnly, UReal)])
    ; ("normal_lpdf", [(DataOnly, UReal); (DataOnly, UReal); (DataOnly, UReal)])
    ; ("add", [(AutoDiffable, UInt); (DataOnly, UReal)])
    ; ("add", [(AutoDiffable, UVector); (DataOnly, UVector)])
    ; ("does_not_exist", [(AutoDiffable, UReal)])
    ; ("normal_lpdf", [(AutoDiffable, UMatrix)]) ] in
  let lookup (name, args) =
    match S.matching_stanlib_function name args with
    | S.UniqueMatch (ret, kind, promotions, location) ->
        S.UniqueMatch (ret, kind Fun_kind.FnPlain, promotions, location)
    | S.AmbiguousMatch result -> S.AmbiguousMatch result
    | S.SignatureErrors result -> S.SignatureErrors result in
  let expected = List.map lookup signatures in
  S.with_stanlib_cache (fun () ->
      for _ = 1 to 3 do
        require (List.map lookup signatures = expected)
          "cached signature result/promotion/error changed";
        S.with_stanlib_cache (fun () ->
            require (List.map lookup signatures = expected)
              "nested signature cache changed results")
      done;
      (try S.with_stanlib_cache (fun () -> raise Exit) with Exit -> ());
      require (List.map lookup signatures = expected)
        "failed nested signature lookup changed outer scope");
  require (List.map lookup signatures = expected)
    "signature scope changed subsequent uncached lookup";
  let reachability_model = {|
    functions {
      real never_called(real x) { return exp(x); }
      real helper(real x) { return x * x; }
      vector rhs(real t, vector y) { return helper(t) * y; }
      real overloaded(real x) { return x + 1; }
      real overloaded(real x, real y) { return x + y; }
    }
    transformed data { real a = overloaded(1.0); }
    parameters { real x; }
    model {
      array[1] vector[1] z = ode_rk45(rhs, rep_vector(x, 1), 0.0, {1.0});
      target += overloaded(z[1, 1], a);
    }
    generated quantities { real check = overloaded(x); }
  |} in
  let pruned = compile ~model_only:true reachability_model in
  let retained name =
    List.exists (fun fn -> String.equal fn.Program.fdname name)
      pruned.functions_block in
  require (not (retained "never_called")) "unreachable UDF survived pruning";
  List.iter (fun name -> require (retained name) ("lost reachable UDF " ^ name))
    ["rhs"; "helper"; "overloaded"];
  require (List.length pruned.functions_block = 4)
    "pruning did not retain both overloads and the transitive ODE callback";
  require (pruned.reverse_mode_log_prob = [] && pruned.unconstrain_array = [])
    "the C++ backend's procedures were written";
  let old = compile reachability_model in
  require (List.length (compile reachability_model).functions_block = 5)
    "general compilation lost an exported function";
  let projected_old =
    {old with functions_block=
       List.filter (fun fn -> retained fn.Program.fdname) old.functions_block} in
  require (String.equal (encode pruned) (encode projected_old))
    "pruning changed a consumed procedure or retained function body";

  List.iter
    (fun (name, code) ->
      let pass_off_bytes = encode (compile ~passes:(passes false) code) in
      let upstream_bytes =
        encode
          (optimize_o0
             ~settings:
               {Stanli_pipeline.production_settings with vectorize_loops= false}
             code) in
      require
        (String.equal pass_off_bytes upstream_bytes)
        ("pass-off output differs from upstream's optimizer over the O0 MIR \
          with the same settings for " ^ name);
      let pass_on_bytes =
        encode (compile ~passes:(passes true) code) in
      require
        (String.equal pass_on_bytes
           (encode (compile ~cache_signatures:false ~passes:(passes true) code)))
        ("signature cache changes portable MIR for " ^ name);
      let production_bytes = compile_portable code in
      require
        (String.equal production_bytes pass_on_bytes)
        ("production output differs from O1 plus vectorize_loops for " ^ name))
    o1_equivalence_models;

  let off = compile ~passes:(passes false) matching_loop in
  let on = compile ~passes:(passes true) matching_loop in
  let production = compile matching_loop in
  require (count_log_prob_fors off > 0) "pass-off removed the matching loop";
  require (count_log_prob_fors on = 0) "pass-on did not vectorize the loop";
  require
    (count_log_prob_fors production = 0)
    "production selection did not vectorize the loop";
  require
    (log_prob_has_vector_density on)
    "pass-on did not produce a vector density statement";
  require
    (log_prob_has_vector_density production)
    "production selection did not produce a vector density statement";

  let side_effect_off =
    compile ~passes:(passes false) side_effect_loop in
  let side_effect_on =
    compile ~passes:(passes true) side_effect_loop in
  require
    (count_log_prob_fors side_effect_on > 0)
    "pass-on removed a side-effecting loop";
  require
    (not (log_prob_has_vector_density side_effect_off))
    "pass-off vectorized the density beside a side effect";
  (* bump_lp stays a call, and an _lp call can read target. *)
  require
    (not (log_prob_has_vector_density side_effect_on))
    "pass-on moved a density whose argument calls an _lp function"

(* A reader for the portable MIR payload written from SCHEMA.md, independent
   of the encoder, so the tests check the documented layout. It rejects any
   tag the schema does not list and any trailing byte. *)
module Wire = struct
  type view = int * int

  type expr =
    {kind: int; name: string; args: expr list; view: view; lit_s: string}

  type item = Arg | Tuple of int * item list

  type stmt =
    | Decl of {id: string; view: view option; data_only: bool}
    | Assign of string * expr
    | Multi of string list * expr
    | Return of expr list
    | Call of {name: string; args: expr list; layout: item list option}
    | Body of int * stmt list
    | Unsupported
    | Other of int * expr list

  type fn =
    { fname: string
    ; arg_views: view list
    ; results: view list
    ; body: stmt list
    ; annotations: (string * string list) list }

  type program =
    { inputs: string list
    ; procedures: stmt list list
    ; functions: fn list
    ; exprs: expr list
    ; leaves: (string * string * (int * int) list) list }

  let decode_base64 text =
    let value c =
      match c with
      | 'A' .. 'Z' -> Char.code c - 65
      | 'a' .. 'z' -> Char.code c - 71
      | '0' .. '9' -> Char.code c + 4
      | '+' -> 62
      | '/' -> 63
      | _ -> failwith "bad base64" in
    let out = Buffer.create (String.length text) in
    let n = String.length text in
    let i = ref 0 in
    while !i < n do
      let q k = if text.[!i + k] = '=' then 0 else value text.[!i + k] in
      let bits = (q 0 lsl 18) lor (q 1 lsl 12) lor (q 2 lsl 6) lor q 3 in
      Buffer.add_char out (Char.chr (bits lsr 16));
      if text.[!i + 2] <> '=' then
        Buffer.add_char out (Char.chr ((bits lsr 8) land 0xff));
      if text.[!i + 3] <> '=' then Buffer.add_char out (Char.chr (bits land 0xff));
      i := !i + 4
    done;
    Buffer.contents out

  let read encoded =
    let module T = Portable_mir_tags in
    let prefix = T.magic_v6 in
    if not (String.starts_with ~prefix encoded) then
      failwith ("missing " ^ prefix);
    let s =
      decode_base64
        (String.sub encoded (String.length prefix)
           (String.length encoded - String.length prefix)) in
    let pos = ref 0 in
    let exprs = ref [] in
    let u8 () =
      let v = Char.code s.[!pos] in
      incr pos; v in
    let u32 () =
      let a = u8 () in let b = u8 () in let c = u8 () in let d = u8 () in
      a lor (b lsl 8) lor (c lsl 16) lor (d lsl 24) in
    let skip n = pos := !pos + n in
    let bool () =
      match u8 () with 0 -> false | 1 -> true | _ -> failwith "bad bool" in
    let string () =
      let n = u32 () in
      let v = String.sub s !pos n in
      skip n; v in
    let list f = List.init (u32 ()) (fun _ -> f ()) in
    let optional f = if bool () then Some (f ()) else None in
    let view () =
      let depth = u8 () in
      let leaf = u8 () in
      if leaf > T.leaf_matrix then
        failwith ("unknown view leaf " ^ string_of_int leaf);
      (depth, leaf) in
    let function_type () =
      ignore (list view); ignore (u8 ()); ignore (bool ()) in
    let rec expr () =
      let kind = u8 () in
      let name = ref "" and args = ref [] and lit_s = ref "" in
      (if kind = T.expr_var then (
         name := string ();
         ignore (optional function_type))
       else if kind = T.expr_lit_int then skip 4
       else if kind = T.expr_lit_real then skip 8
       else if kind = T.expr_lit_str then lit_s := string ()
       else if kind = T.expr_fun_app then (
         ignore (u8 ());
         name := string ();
         ignore (u8 ());
         ignore (bool ());
         args := list expr)
       else if kind = T.expr_unsupported then ()
       else if kind >= T.expr_promotion && kind <= T.expr_index_multi then
         args := list expr
       else failwith ("unknown expression kind " ^ string_of_int kind));
      let v = view () in
      ignore (bool ()); ignore (bool ()); ignore (string ());
      let e = {kind; name= !name; args= !args; view= v; lit_s= !lit_s} in
      exprs := e :: !exprs;
      e in
    let transform () =
      let kind = u8 () in
      if kind > T.transform_unsupported then
        failwith ("unknown transform kind " ^ string_of_int kind);
      ignore (list expr); ignore (string ()) in
    let rec sized () =
      let base = string () in
      ignore (list expr);
      let elem = string () in
      ignore (string ());
      if base = "STuple" || (base = "SArray" && elem = "STuple") then
        ignore (list sized) in
    let rec item () =
      let k = u8 () in
      if k = T.print_item_arg then Arg
      else if k = T.print_item_tuple then
        let depth = u8 () in
        Tuple (depth, list item)
      else failwith ("unknown print item " ^ string_of_int k) in
    let rec stmt () =
      let k = u8 () in
      if k = T.stmt_decl then
        let id = string () in
        let v =
          let dt = u8 () in
          if dt = T.decl_sized then (sized (); None)
          else if dt = T.decl_unsized then (
            let v = view () in
            ignore (string ());
            Some v)
          else failwith "bad decl type" in
        let data_only = bool () in
        if bool () then ignore (expr ());
        ignore (optional transform); ignore (list expr); ignore (string ());
        Decl {id; view= v; data_only}
      else if k = T.stmt_assignment then
        let lhs = string () in
        ignore (list expr);
        let rhs = expr () in
        ignore (string ());
        Assign (lhs, rhs)
      else if k = T.stmt_target_pe || k = T.stmt_jacobian_pe then
        let e = expr () in
        ignore (string ());
        Other (k, [e])
      else if k = T.stmt_block || k = T.stmt_s_list then
        let b = list stmt in
        ignore (string ());
        Body (k, b)
      else if k = T.stmt_for then
        let () = ignore (string ()); ignore (expr ()); ignore (expr ()) in
        let b = list stmt in
        ignore (string ());
        Body (T.stmt_for, b)
      else if k = T.stmt_if_else || k = T.stmt_while then
        let () = ignore (expr ()) in
        let b = list stmt in
        ignore (string ());
        Body (k, b)
      else if k = T.stmt_nr_fun_app then
        let () = ignore (u8 ()) in
        let name = string () in
        ignore (u8 ());
        let args = list expr in
        let layout =
          let p = u8 () in
          if p = T.stmt_payload_none then None
          else if p = T.stmt_payload_check then (
            transform (); ignore (string ()); ignore (expr ()); None)
          else if p = T.stmt_payload_write_param then (
            ignore (optional transform); ignore (expr ()); None)
          else if p = T.stmt_payload_print_layout then Some (list item)
          else failwith ("unknown payload " ^ string_of_int p) in
        ignore (string ());
        Call {name; args; layout}
      else if k = T.stmt_return then
        let values = list expr in
        ignore (string ());
        Return values
      else if k = T.stmt_break || k = T.stmt_continue then Other (k, [])
      else if k = T.stmt_skip then (ignore (string ()); Other (T.stmt_skip, []))
      else if k = T.stmt_unsupported then (ignore (string ()); Unsupported)
      else if k = T.stmt_multi_assign then
        let targets = list string in
        if List.length targets < 2 then
          failwith "MultiAssign of fewer than two values";
        let call = expr () in
        ignore (string ());
        Multi (targets, call)
      else failwith ("unknown statement kind " ^ string_of_int k) in
    let inputs = list (fun () -> let n = string () in sized (); n) in
    let prepare = list stmt in
    let log_prob = list stmt in
    let gq = list stmt in
    ignore (u32 ()); ignore (u32 ());
    let functions =
      list (fun () ->
          let fname = string () in
          ignore (list string);
          let arg_views = list view in
          ignore (list bool);
          let results = list view in
          let body = list stmt in
          let annotations =
            list (fun () ->
                let name = string () in
                (name, list string)) in
          {fname; arg_views; results; body; annotations}) in
    ignore
      (list (fun () ->
           ignore (string ()); ignore (u8 ()); sized (); ignore (list string)));
    let inits = list stmt in
    let leaves =
      list (fun () ->
          let variable = string () in
          let base = string () in
          let path = list (fun () -> let b = u32 () in (b, u32 ())) in
          (variable, base, path)) in
    if !pos <> String.length s then failwith "trailing payload bytes";
    { inputs
    ; procedures= [prepare; log_prob; gq; inits]
    ; functions
    ; exprs= !exprs
    ; leaves }

  let rec stmts_of = function
    | Body (_, body) -> body @ List.concat_map stmts_of body
    | _ -> []

  let all_stmts program =
    let roots =
      List.concat program.procedures
      @ List.concat_map (fun fn -> fn.body) program.functions in
    roots @ List.concat_map stmts_of roots

  let rec exprs_of e = e :: List.concat_map exprs_of e.args

  let stmt_exprs = function
    | Assign (_, e) | Multi (_, e) -> exprs_of e
    | Return es | Call {args= es; _} | Other (_, es) ->
        List.concat_map exprs_of es
    | Decl _ | Body _ | Unsupported -> []

  let has_unsupported program =
    List.mem Unsupported (all_stmts program)
    || List.exists (fun e -> e.kind = Portable_mir_tags.expr_unsupported) program.exprs
end

let find_function (program : Wire.program) name =
  List.find (fun fn -> fn.Wire.fname = name) program.functions

let tuple_wire_tests () =
  require (Stanli_ir.tuple_leaf_name "x" [2; 1] = "x.2.1")
    "tuple_leaf_name did not join the components with dots";
  require (Stanli_ir.tuple_leaf_name "x" [] = "x")
    "tuple_leaf_name changed a name without components";
  (* Every ordinary model reads back exactly under the documented layout,
     with no tuple tag and an empty leaf list. *)
  List.iter
    (fun (name, code) ->
      let program = Wire.read (compile_portable code) in
      require (program.leaves = []) ("tuple leaves for " ^ name))
    o1_equivalence_models;
  let functions = Wire.read (compile_portable {|
    functions {
      void hello(real x) { print(x); return; }
      real g(real x) { if (x > 0) return x; return -x; }
      vector h(vector v) { return 2 * v; }
    }
    parameters { real x; }
    model { hello(x); target += g(x) + sum(h(rep_vector(x, 2))); }
  |}) in
  let returns fn =
    List.filter_map
      (function Wire.Return values -> Some (List.length values) | _ -> None)
      (Wire.all_stmts {functions with procedures= []; functions= [fn]}) in
  let hello = find_function functions "hello" in
  let g = find_function functions "g" in
  let h = find_function functions "h" in
  require (hello.results = []) "a void function has a result";
  require (returns hello = [0]) "a void return carries a value";
  require (g.results = [(0, 2)]) "a real function's result is not one Real";
  require (returns g = [1; 1]) "a real function's returns are not one value";
  require (h.results = [(0, 4)]) "a vector function's result is not one Vector";
  require (h.arg_views = [(0, 4)]) "a vector argument is not one Vector";
  (* A tuple-returning call the compiler did not inline: its temporary becomes
     one declaration per leaf and one MultiAssign, and each component read
     becomes a read of its leaf. *)
  let calls = Wire.read (encode (compile_o0 {|
    functions {
      tuple(real, vector) f(real x, vector v) { return (x * 2, v * x); }
    }
    data { matrix[3, 3] A; }
    parameters { real x; vector[2] v; }
    model {
      tuple(matrix[3, 3], matrix[3, 3]) t = qr_thin(A * x);
      tuple(real, vector[2]) u = f(x, v);
      target += sum(t.1) + sum(t.2) + u.1 + sum(u.2);
    }
  |})) in
  require (not (Wire.has_unsupported calls))
    "a split tuple temporary left an unsupported node";
  (* A component read in a size, an initializer, a loop bound. *)
  let sizes = Wire.read (encode (compile_o0 {|
    functions { tuple(int, real) f(real x) { return (2, x); } }
    parameters { real x; }
    model {
      tuple(int, real) t = f(x);
      vector[t.1] v = rep_vector(t.2, t.1);
      real s = t.2;
      for (i in 1:t.1) target += v[i];
      target += s;
    }
  |})) in
  require (not (Wire.has_unsupported sizes))
    "a component read in a size or initializer is unsupported";
  let f = find_function calls "f" in
  require (f.results = [(0, 2); (0, 4)])
    "a tuple function's results are not its leaves";
  require (returns f = [2]) "a tuple return does not list its leaves";
  let log_prob = List.nth calls.procedures 1 in
  let stmts = log_prob @ List.concat_map Wire.stmts_of log_prob in
  let multi =
    List.filter_map
      (function Wire.Multi (targets, call) -> Some (targets, call) | _ -> None)
      stmts in
  require
    (List.map (fun (targets, call) -> (targets, call.Wire.name, call.view)) multi
     = [ (["tuple.tmp1.1"; "tuple.tmp1.2"], "qr_thin", (0, 0))
       ; (["tuple.tmp2.1"; "tuple.tmp2.2"], "f", (0, 0)) ])
    "a tuple-returning call is not a MultiAssign to its temporary's leaves";
  let decls =
    List.filter_map
      (function Wire.Decl {id; data_only; _} -> Some (id, data_only) | _ -> None)
      stmts in
  let leaves =
    [ "tuple.tmp1.1"; "tuple.tmp1.2"; "tuple.tmp2.1"; "tuple.tmp2.2"; "t.1"
    ; "t.2"; "u.1"; "u.2" ] in
  List.iter
    (fun leaf ->
      require (List.mem (leaf, false) decls) ("leaf " ^ leaf ^ " not declared"))
    leaves;
  let reads =
    List.concat_map Wire.stmt_exprs stmts
    |> List.filter_map (fun e ->
           if e.Wire.kind = Portable_mir_tags.expr_var then Some e.name else None) in
  List.iter
    (fun leaf -> require (List.mem leaf reads) ("leaf " ^ leaf ^ " not read"))
    leaves;
  (* Tuple inputs and outputs list their leaves with typed paths. A model
     whose tuples the compiler has not split yet still encodes: what cannot
     be written becomes unsupported rather than an error. *)
  let interface = Wire.read (compile_portable {|
    functions {
      tuple(real, vector) f(real x, vector v) { return (x * 2, v * x); }
    }
    data {
      array[2] tuple(real, vector[2]) p;
      tuple(real, array[3] tuple(int, real)) q;
    }
    parameters { tuple(real, real) r; }
    model {
      tuple(real, vector[2]) u = f(r.1, p[1].2);
      target += u.1 + sum(u.2) + q.1;
      print(p, (r.1, 3));
    }
    generated quantities { tuple(int, real) g = (1, r.2); }
  |}) in
  require
    (interface.leaves
     = [ ("p.1", "p", [(1, 1)]); ("p.2", "p", [(1, 2)])
       ; ("q.1", "q", [(0, 1)]); ("q.2.1", "q", [(0, 2); (1, 1)])
       ; ("q.2.2", "q", [(0, 2); (1, 2)])
       ; ("r.1", "r", [(0, 1)]); ("r.2", "r", [(0, 2)])
       ; ("g.1", "g", [(0, 1)]); ("g.2", "g", [(0, 2)]) ])
    "tuple leaves of the inputs and outputs are wrong";
  require (interface.inputs = ["p"; "q"]) "tuple inputs lost"

(* print, reject and fatal_error take an array of tuples, in the form that
   Stanli_tuples leaves it, as its leaves and a layout. *)
let tuple_print_test () =
  let mir = compile_o0 {|
    transformed data {
      array[2] real a;
      array[2] vector[2] b;
      array[2] int c;
      real s = 1;
      print(s);
    }
  |} in
  let open UnsizedType in
  let expr type_ pattern =
    {Expr.meta= {Expr.Typed.Meta.empty with type_; adlevel= DataOnly}; pattern} in
  let var type_ name = expr type_ (Expr.Pattern.Var name) in
  let tuple type_ args =
    expr type_ (Expr.Pattern.FunApp (Fun_kind.CompilerInternal FnMakeTuple, args)) in
  let nested =
    tuple (UArray (UTuple [UReal; UTuple [UInt; UVector]]))
      [ var (UArray UReal) "a"
      ; tuple (UArray (UTuple [UInt; UVector]))
          [var (UArray UInt) "c"; var (UArray UVector) "b"] ] in
  let rewrite (stmt : Stmt.Located.t) =
    match stmt.pattern with
    | NRFunApp ((CompilerInternal FnPrint as kind), _) ->
        { stmt with
          pattern=
            SList
              [ stmt
              ; {stmt with pattern= NRFunApp (kind, [nested])} ] }
    | _ -> stmt in
  let program =
    Wire.read (encode {mir with prepare_data= List.map rewrite mir.prepare_data}) in
  let calls =
    List.filter_map
      (function
        | Wire.Call {name= "FnPrint"; args; layout} ->
            Some
              ( List.map
                  (fun e ->
                    if e.Wire.kind = Portable_mir_tags.expr_lit_str then e.lit_s
                    else e.name)
                  args
              , layout )
        | _ -> None)
      (Wire.all_stmts program) in
  require
    (calls
     = [ (["s"], None)
       ; ( ["a"; "c"; "b"]
         , Some Wire.[Tuple (1, [Arg; Tuple (0, [Arg; Arg])])] ) ])
    "print of tuples has the wrong arguments or layout"

(* A nested array of tuples printed from source keeps its nesting in the
   layout. *)
let tuple_print_source_test () =
  let program = Wire.read (compile_portable {|
    parameters { real x; }
    model { x ~ normal(0, 1); }
    generated quantities {
      array[2] tuple(int, tuple(real, vector[2])) g;
      for (i in 1:2) g[i] = (i, (2 * i * x, [i * x, 2 * i * x]'));
      print("g=", g);
    }
  |}) in
  require (not (Wire.has_unsupported program))
    "printing a nested array of tuples left an unsupported node";
  let layouts =
    List.filter_map
      (function
        | Wire.Call {name= "FnPrint"; layout; _} -> Some layout | _ -> None)
      (Wire.all_stmts program) in
  require
    (layouts = [Some Wire.[Arg; Tuple (1, [Arg; Tuple (0, [Arg; Arg])])]])
    "a nested array of tuples printed from source has the wrong layout";
  (* A tuple outside an array is printed as string literals around its
     leaves, as stan_print writes it, and needs no layout. *)
  let plain = Wire.read (compile_portable {|
    transformed data { real s = 1; print((s, (2, s))); }
  |}) in
  let printed =
    List.filter_map
      (function
        | Wire.Call {name= "FnPrint"; args; layout} ->
            Some
              ( List.map
                  (fun e ->
                    if e.Wire.kind = Portable_mir_tags.expr_lit_str then e.lit_s
                    else "?")
                  args
              , layout )
        | _ -> None)
      (Wire.all_stmts plain) in
  require
    (printed = [(["("; "?"; ","; "("; "?"; ","; "?"; ")"; ")"], None)])
    "a tuple outside an array is not spelled with string literals"

(* Splitting tuple arguments can make two overloads take the same arguments;
   a forward declaration and its definition are not overloads. *)
let split_overload_test () =
  ignore (compile_portable {|
    functions { real f(real a); real f(real a) { return a; } }
    parameters { real x; }
    model { target += f(x); }
  |});
  let mir = compile_o0 {|
    functions {
      real f(real a, real b) { return a + b; }
      real f(real a, int b) { return a * b; }
    }
    parameters { real x; }
    model { target += f(x, x) + f(x, 1); }
  |} in
  let same =
    match mir.functions_block with
    | first :: second :: rest ->
        first :: {second with fdargs= first.fdargs} :: rest
    | _ -> failwith "expected two overloads" in
  match encode {mir with functions_block= same} with
  | _ -> failwith "colliding overloads were encoded"
  | exception Stanli_ir.Not_supported message ->
      require
        (String.starts_with ~prefix:"user function f has overloads" message)
        ("unexpected overload message: " ^ message)

(* Phase A's own failures: a promotion around a call it did not inline, a
   statement it cannot rewrite, and overloads its split makes collide. *)
let tuple_phase_a_tests () =
  let unsupported_error code =
    match
      (Stanli_pipeline.compile_portable ~model_name:"phase_a_test" code).result
    with
    | Error (Stanli_pipeline.Unsupported message) -> message
    | Error (Stanli_pipeline.Internal_error message) ->
        failwith ("an internal error instead of a compile error: " ^ message)
    | Error (Frontend_error _) -> failwith "a frontend error"
    | Ok _ -> failwith "compiled" in
  let promoted = Wire.read (compile_portable {|
    functions {
      tuple(int, real) g(real x) { return (2, x); }
      real f(real x) {
        tuple(real, real) u = g(x);
        tuple(real, real) w;
        w = g(x + 1);
        return u.1 * u.2 + w.1 * w.2;
      }
      tuple(real, real) h(real x) { return g(x); }
    }
    parameters { real x; }
    model { target += f(x); }
  |}) in
  require (not (Wire.has_unsupported promoted))
    "a promotion around a tuple call left an unsupported node";
  List.iter (fun compile_at ->
  match (compile_at {|
    functions {
      tuple(int, real) g(real x) { return (2, x); }
    }
    parameters { real x; }
    model { tuple(real, real) u = g(x); target += u.1 * u.2; }
    generated quantities { tuple(real, real) q = g(x); }
  |}).Stanli_pipeline.result with
  | Ok mir -> require (not (Wire.has_unsupported (Wire.read (encode mir))))
      ("a promotion around a tuple call left an unsupported node: " ^ Sexplib0.Sexp.to_string_hum (Program.Typed.sexp_of_t mir))
  | Error _ -> failwith "promotion model did not compile")
    [ (fun code -> Stanli_pipeline.compile_mir ~passes:No_passes
                     ~model_name:"pass_selection_test" code)
    ; compile_result ~passes:Stanli_pipeline.Shipping ];
  (* A statement Phase A cannot rewrite: a check of a whole tuple. Over a
     split tuple it names the variable; over a tuple expression it is left
     for the runtime to refuse. *)
  let mir = lower {|
    parameters { real x; }
    model { tuple(real, real) t = (x, x); target += t.1; }
  |} in
  let tuple_type = UnsizedType.UTuple [UReal; UReal] in
  let tuple_expr pattern : Expr.Typed.t =
    { pattern
    ; meta=
        { Expr.Typed.Meta.empty with
          type_= tuple_type
        ; adlevel= TupleAD [AutoDiffable; AutoDiffable] } } in
  let check var : Stmt.Located.t =
    { pattern=
        NRFunApp
          ( CompilerInternal
              (FnCheck {trans= Transformation.Lower (Expr.Helpers.int 0); var_name= "t"; var})
          , [Expr.Helpers.int 0] )
    ; meta= Location_span.empty } in
  let with_check var =
    let rec add (stmt : Stmt.Located.t) =
      match stmt.pattern with
      | Block body -> {stmt with pattern= Block (List.map add body @ [check var])}
      | _ -> stmt in
    {mir with log_prob= List.map add mir.log_prob} in
  (match Stanli_tuples.scalarize (with_check (tuple_expr (Var "t"))) with
  | _ -> failwith "a check of a split tuple was left unrewritten"
  | exception Stanli_ir.Not_supported message ->
      require
        (String.equal message
           "stanli does not support checking a whole tuple (t) yet")
        ("unexpected message: " ^ message));
  let x = {Expr.Typed.Meta.empty with type_= UReal; adlevel= AutoDiffable} in
  ignore
    (Stanli_tuples.scalarize
       (with_check
          (tuple_expr
             (FunApp
                ( CompilerInternal FnMakeTuple
                , [{pattern= Var "x"; meta= x}; {pattern= Var "x"; meta= x}] )))));
  let message = unsupported_error {|
    functions {
      real f(tuple(real, real) t) { return t.1; }
      real f(real a, real b) { return a + b; }
    }
    parameters { real x; }
    model { target += f((x, x)) + f(x, x); }
  |} in
  require
    (String.starts_with ~prefix:"user function f has overloads" message)
    ("unexpected overload message: " ^ message)

let has_user_call name (mir : Program.Typed.t) =
  let rec expr (e : Expr.Typed.t) =
    (match e.pattern with
     | Expr.Pattern.FunApp (Fun_kind.UserDefined (called, _), _) ->
         String.equal called name
     | _ -> false)
    || Expr.Pattern.fold (fun found e -> found || expr e) false e.pattern in
  let rec stmt (s : Stmt.Located.t) =
    Stmt.Pattern.fold (fun found e -> found || expr e)
      (fun found s -> found || stmt s) false s.pattern in
  List.exists stmt mir.log_prob

let parse_passes spec =
  match Stanli_pipeline.parse_pass_override spec with
  | Ok passes -> passes
  | Error message -> failwith ("--passes " ^ spec ^ ": " ^ message)

let pass_override_tests () =
  let code =
    {|
    functions { real sq(real x) { return x * x; } }
    data { int N; vector[N] y; }
    parameters { real mu; }
    model {
      real s = sq(mu);
      for (n in 1:N) y[n] ~ normal(mu, 1 + s);
    }
  |} in
  let mir passes =
    match
      Stanli_pipeline.compile_mir ~passes ~model_name:"pass_selection_test"
        code
    with
    | {result= Ok mir; _} -> mir
    | {result= Error _; _} -> failwith "pass override did not compile" in
  let portable ?passes () =
    match
      Stanli_pipeline.compile_portable ?passes ~model_name:"pass_selection_test"
        code
    with
    | {result= Ok encoded; _} -> encoded
    | {result= Error _; _} -> failwith "pass override did not compile" in
  require
    (String.equal (encode (mir (parse_passes "none")))
       (encode (Stanli_tuples.scalarize (lower code))))
    "--passes none is not the split, unoptimized MIR";
  require
    (String.equal (portable ~passes:(parse_passes "o1") ()) (portable ()))
    "--passes o1 differs from the production output";
  let production_list =
    "constant_propagation,copy_propagation,dead_code_elimination,\
     vectorize_loops,list_collapsing" in
  require
    (String.equal
       (portable ~passes:(parse_passes production_list) ())
       (portable ()))
    "the production pass list differs from the production output";
  require
    (has_user_call "sq" (mir (parse_passes "none")))
    "the O0 model lost its user function call";
  let inlined = mir (parse_passes "function_inlining") in
  require (not (has_user_call "sq" inlined))
    "function_inlining alone left the user function call";
  require
    (count_log_prob_fors inlined = 1)
    "function_inlining alone vectorized or unrolled the loop";
  let no_vec = mir (parse_passes "o1,-vectorize_loops") in
  require
    (count_log_prob_fors no_vec = 1)
    "o1,-vectorize_loops still vectorized the loop";
  require
    (String.equal (encode no_vec) (encode (compile ~passes:(passes false) code)))
    "o1,-vectorize_loops differs from production_settings with vectorize_loops=false";
  let o1_with_inline = mir (parse_passes "o1,function_inlining") in
  require
    (not (has_user_call "sq" o1_with_inline))
    "o1,function_inlining did not inline the user function";
  (match Stanli_pipeline.parse_pass_override "o1,-bogus" with
   | Ok _ -> failwith "an unknown negated pass name was accepted"
   | Error _ -> ());
  (match Stanli_pipeline.parse_pass_override "o1,-preserve_stability" with
   | Ok _ -> failwith "o1,-preserve_stability was accepted"
   | Error _ -> ());
  match Stanli_pipeline.parse_pass_override "function_inlining,bogus" with
  | Ok _ -> failwith "an unknown pass name was accepted"
  | Error message ->
      let mentions word =
        let n = String.length word in
        let rec at i =
          i + n <= String.length message
          && (String.equal (String.sub message i n) word || at (i + 1)) in
        at 0 in
      require
        (mentions "bogus" && mentions "lazy_code_motion"
       && mentions "optimize_soa")
        ("the unknown-pass error does not name the pass and the valid names: "
       ^ message)

(* @vjp(g) on f: g, which no body calls, survives --model-only pruning along
   with what g calls; the annotation reaches the wire with its argument; it
   draws no warning. And --stdlib reaches stanc3's typechecker. *)
let vjp_tests () =
  let model = {|
    functions {
      real scale(real x) { return 3 * x; }
      real f_vjp(real x, real y, real dy) { return dy * scale(x); }
      real unrelated(real x) { return x; }
      @vjp(f_vjp)
      real f(real x) { return x * x; }
    }
    parameters { real x; }
    model { target += f(x); }
  |} in
  let names mir =
    List.map (fun fn -> fn.Program.fdname) mir.Program.functions_block in
  let pruned = names (compile ~model_only:true model) in
  List.iter
    (fun name -> require (List.mem name pruned) ("pruning lost " ^ name))
    ["f"; "f_vjp"; "scale"];
  require (not (List.mem "unrelated" pruned)) "pruning kept an unused UDF";
  let compiled =
    Stanli_pipeline.compile_portable ~model_name:"vjp_test" model in
  require (compiled.warnings = []) "@vjp drew a warning";
  let encoded =
    match compiled.result with
    | Ok encoded -> encoded
    | Error _ -> failwith "the @vjp model did not compile" in
  let program = Wire.read encoded in
  require
    ((find_function program "f").annotations = [("vjp", ["f_vjp"])])
    "the wire lost f's @vjp(f_vjp)";
  require ((find_function program "f_vjp").annotations = [])
    "an unannotated function has annotations on the wire";
  let shadow = {|
    functions {
      real normal_lpdf(real y, real mu, real sigma) {
        return -0.5 * square((y - mu) / sigma) - log(sigma);
      }
    }
  |} in
  let compiles ~stdlib_mode =
    Result.is_ok
      (Stanli_pipeline.compile_portable ~stdlib_mode ~model_name:"stdlib_test"
         shadow)
        .result in
  require (compiles ~stdlib_mode:true) "--stdlib did not allow normal_lpdf";
  require
    (not (compiles ~stdlib_mode:false))
    "a user model redefined normal_lpdf without --stdlib"


let tuple_correctness_tests () =
  (* 1. 1-tuple returns: tuple(real,), tuple(tuple(real,),), array[] tuple(real,)
        at O0 and O1, plus tuple(real,) input/output metadata. *)
  let one_tuple_model = {|
    functions {
      tuple(real,) single_real(real x) { return (x + 1,); }
      tuple(tuple(real,),) nested_single(real x) { return ((x * 2,),); }
      array[] tuple(real,) arr_single(real x) { return {(x,), (x + 3,)}; }
    }
    data {
      tuple(real,) d;
    }
    parameters {
      tuple(real,) p;
    }
    model {
      tuple(real,) a = single_real(p.1);
      tuple(tuple(real,),) b = nested_single(d.1);
      array[2] tuple(real,) c = arr_single(p.1);
      target += -0.5 * square(a.1 + b.1.1 + c[1].1 + c[2].1);
    }
    generated quantities {
      tuple(real,) g = single_real(p.1);
    }
  |} in
  List.iter
    (fun (label, passes) ->
      let mir =
        match
          (Stanli_pipeline.compile_mir ~passes ~model_name:"one_tuple"
             one_tuple_model)
            .result
        with
        | Ok mir -> mir
        | Error (Stanli_pipeline.Internal_error m | Unsupported m) -> failwith (label ^ ": 1-tuple model error: " ^ m)
        | Error (Stanli_pipeline.Frontend_error e) -> failwith (label ^ ": 1-tuple frontend error: " ^ Fmt.str "%a" (Frontend.Errors.pp ~printed_filename:"one_tuple" ~code:one_tuple_model) e) in
      check_tuple_boundaries mir;
      let encoded = encode mir in
      let program = Wire.read encoded in
      require (not (Wire.has_unsupported program))
        (label ^ ": 1-tuple model left an unsupported node");
      let multi =
        List.filter
          (function Wire.Multi _ -> true | _ -> false)
          (Wire.all_stmts program) in
      require (multi = []) (label ^ ": 1-tuple calls emitted MultiAssign");
      let check_fn name expected =
        let f = find_function program name in
        require (f.results = [expected])
          (label ^ ": wrong result view for " ^ name) in
      check_fn "single_real" (0, 2);
      check_fn "nested_single" (0, 2);
      check_fn "arr_single" (1, 2);
      require
        (program.leaves
         = [("d.1", "d", [(0, 1)]); ("p.1", "p", [(0, 1)]); ("g.1", "g", [(0, 1)])])
        (label ^ ": tuple(real,) input/output leaf metadata changed"))
    [ ("O0", Stanli_pipeline.No_passes)
    ; ("O1", Stanli_pipeline.Shipping) ];

  (* 2. Side-effect retention in size(), indexed array projection, Promotion
        projection, and row-major hoisting in FnMakeArray. *)
  let count_calls name stmts =
    let n = ref 0 in
    let rec expr (e : Expr.Typed.t) =
      (match e.pattern with
      | FunApp (UserDefined (fn, _), _) when String.equal fn name -> incr n
      | _ -> ());
      Expr.Pattern.fold (fun () e -> expr e) () e.pattern in
    let rec stmt (s : Stmt.Located.t) =
      Stmt.Pattern.fold (fun () e -> expr e) (fun () s -> stmt s) () s.pattern
    in
    List.iter stmt stmts;
    !n in
  let effects_model = {|
    functions {
      real bump_lp(real x) {
        target += -square(x);
        return x;
      }
    }
    parameters { real x; }
    model {
      real acc = 0.0;
      for (el in {(1, bump_lp(x)), (2, bump_lp(x))}) {
        acc += el.1;
      }
      real v = {(1.0, bump_lp(x))}[1].1;
      target += -0.5 * square(x) + 0.0 * (acc + v);
    }
  |} in
  List.iter
    (fun (label, passes) ->
      let mir =
        match
          (Stanli_pipeline.compile_mir ~passes ~model_name:"tuple_effects"
             effects_model)
            .result
        with
        | Ok mir -> mir
        | Error (Stanli_pipeline.Internal_error m | Unsupported m) -> failwith (label ^ ": tuple effects error: " ^ m)
        | Error (Stanli_pipeline.Frontend_error e) -> failwith (label ^ ": tuple effects frontend error: " ^ Fmt.str "%a" (Frontend.Errors.pp ~printed_filename:"effects" ~code:effects_model) e) in
      check_tuple_boundaries mir;
      let calls = count_calls "bump_lp" mir.log_prob in
      require (calls = 3)
        (Printf.sprintf "%s: expected 3 bump_lp calls, got %d" label calls);
      let program = Wire.read (encode mir) in
      require (not (Wire.has_unsupported program))
        (label ^ ": tuple effects model left an unsupported node"))
    [ ("O0", Stanli_pipeline.No_passes)
    ; ("O1", Stanli_pipeline.Shipping) ];

  (* Promotion(FnMakeTuple(1, bump_lp(x)), tuple(real, real)).1 must retain bump_lp *)
  let promo_mir : Program.Typed.t =
    let loc = Location_span.empty in
    let mk_e pattern type_ adlevel : Expr.Typed.t =
      {pattern; meta= Expr.Typed.Meta.create ~type_ ~adlevel ~loc ()} in
    let bump_call =
      mk_e
        (FunApp (UserDefined ("bump_lp", FnTarget), [mk_e (Var "x") UReal AutoDiffable]))
        UReal AutoDiffable in
    let tup =
      mk_e
        (FunApp (CompilerInternal FnMakeTuple, [mk_e (Lit (Int, "1")) UInt DataOnly; bump_call]))
        (UTuple [UInt; UReal]) (TupleAD [DataOnly; AutoDiffable]) in
    let promoted =
      mk_e
        (Promotion (tup, UTuple [UReal; UReal], TupleAD [AutoDiffable; AutoDiffable]))
        (UTuple [UReal; UReal]) (TupleAD [AutoDiffable; AutoDiffable]) in
    let proj = mk_e (TupleProjection (promoted, 1)) UReal AutoDiffable in
    { Program.functions_block= []
    ; input_vars= []
    ; prepare_data= []
    ; log_prob= [{pattern= TargetPE proj; meta= loc}]
    ; generate_quantities= []
    ; transform_inits= []
    ; output_vars= []
    ; prog_name= "promo_proj"
    ; prog_path= ""
    ; reverse_mode_log_prob= []
    ; unconstrain_array= [] } in
  let promo_split = Stanli_tuples.scalarize promo_mir in
  require (count_calls "bump_lp" promo_split.log_prob = 1)
    "Promotion projected to .1 dropped sibling bump_lp side effect";

  (* size({(1, bump_lp(x)), (2, bump_lp(x))}) and FnLength({(1, bump_lp(x))}) *)
  let size_mir : Program.Typed.t =
    let loc = Location_span.empty in
    let mk_e pattern type_ adlevel : Expr.Typed.t =
      {pattern; meta= Expr.Typed.Meta.create ~type_ ~adlevel ~loc ()} in
    let bump_call =
      mk_e
        (FunApp (UserDefined ("bump_lp", FnTarget), [mk_e (Var "x") UReal AutoDiffable]))
        UReal AutoDiffable in
    let pair n =
      mk_e
        (FunApp (CompilerInternal FnMakeTuple, [mk_e (Lit (Int, string_of_int n)) UInt DataOnly; bump_call]))
        (UTuple [UInt; UReal]) (TupleAD [DataOnly; AutoDiffable]) in
    let arr2 =
      mk_e
        (FunApp (CompilerInternal FnMakeArray, [pair 1; pair 2]))
        (UArray (UTuple [UInt; UReal])) (TupleAD [DataOnly; AutoDiffable]) in
    let arr1 =
      mk_e
        (FunApp (CompilerInternal FnMakeArray, [pair 1]))
        (UArray (UTuple [UInt; UReal])) (TupleAD [DataOnly; AutoDiffable]) in
    let sz2 = mk_e (FunApp (StanLib ("size", FnPlain), [arr2])) UInt DataOnly in
    let len1 = mk_e (FunApp (CompilerInternal FnLength, [arr1])) UInt DataOnly in
    { Program.functions_block= []
    ; input_vars= []
    ; prepare_data= []
    ; log_prob=
        [ {pattern= TargetPE sz2; meta= loc}
        ; {pattern= TargetPE len1; meta= loc} ]
    ; generate_quantities= []
    ; transform_inits= []
    ; output_vars= []
    ; prog_name= "size_effects"
    ; prog_path= ""
    ; reverse_mode_log_prob= []
    ; unconstrain_array= [] } in
  let size_split = Stanli_tuples.scalarize size_mir in
  require (count_calls "bump_lp" size_split.log_prob = 3)
    "size/FnLength on array of tuples dropped bump_lp side effects";

  (* Row-major hoisting order in FnMakeArray: normal_rng means (0, 10, 100, 1000) *)
  let rng_order_model = {|
    generated quantities {
      array[2] tuple(real, real) a = {
        (normal_rng(0, 1), normal_rng(10, 1)),
        (normal_rng(100, 1), normal_rng(1000, 1))
      };
    }
  |} in
  let rng_mir =
    match
      (Stanli_pipeline.compile_mir ~passes:Stanli_pipeline.No_passes
         ~model_name:"rng_order" rng_order_model)
        .result
    with
    | Ok mir -> mir
    | Error _ -> failwith "rng_order model did not compile" in
  check_tuple_boundaries rng_mir;
  let rng_means = ref [] in
  let rec collect_rng_expr (e : Expr.Typed.t) =
    (match e.pattern with
    | FunApp (StanLib ("normal_rng", _), {pattern= Lit (_, s); _} :: _) ->
        rng_means := s :: !rng_means
    | _ -> ());
    Expr.Pattern.fold (fun () e -> collect_rng_expr e) () e.pattern in
  let rec collect_rng_stmt (s : Stmt.Located.t) =
    Stmt.Pattern.fold (fun () e -> collect_rng_expr e)
      (fun () s -> collect_rng_stmt s) () s.pattern in
  List.iter collect_rng_stmt rng_mir.generate_quantities;
  require (List.rev !rng_means = ["0"; "10"; "100"; "1000"])
    ("FnMakeArray reordered normal_rng calls: "
    ^ String.concat "," (List.rev !rng_means));

  (* Pure tuple expressions incur zero tuple.tmp* temporaries. *)
  let pure_model = {|
    parameters { real x; }
    model {
      array[2] tuple(real, real) a = {(x, x + 1), (x + 2, x + 3)};
      real y = (x, x + 1).1;
      target += -0.5 * square(a[1].1 + a[2].2 + y);
    }
  |} in
  let pure_mir =
    match
      (Stanli_pipeline.compile_mir ~passes:Stanli_pipeline.No_passes
         ~model_name:"pure_tuples" pure_model)
        .result
    with
    | Ok mir -> mir
    | Error _ -> failwith "pure_tuples model did not compile" in
  let has_tmp stmts =
    let found = ref false in
    let rec stmt (s : Stmt.Located.t) =
      (match s.pattern with
      | Decl {decl_id; _} when String.starts_with ~prefix:"tuple.tmp" decl_id ->
          found := true
      | _ -> ());
      Stmt.Pattern.fold (fun () _ -> ()) (fun () s -> stmt s) () s.pattern in
    List.iter stmt stmts;
    !found in
  require (not (has_tmp pure_mir.log_prob))
    "pure tuple expressions created unnecessary temporaries";

  (* 3. --model-only prunes unreachable functions with unsupported tuple
        constructs (e.g. colliding split overloads) before tuple splitting
        and encoding. *)
  let unreachable_unsupported = {|
    functions {
      real bad_unused(tuple(real, real) t) { return t.1; }
      real bad_unused(real a, real b) { return a + b; }
      tuple(real, real) used_pair(real x) {
        return (x, x + 1);
      }
    }
    parameters { real x; }
    model {
      tuple(real, real) p = used_pair(x);
      target += -0.5 * square(p.1 + p.2);
    }
  |} in
  (match
     (Stanli_pipeline.compile_portable ~model_only:false ~model_name:"bad_all"
        unreachable_unsupported)
       .result
   with
  | Error (Stanli_pipeline.Unsupported _) -> ()
  | _ -> failwith "unpruned compile did not reject unreachable colliding overloads");
  (match
    (Stanli_pipeline.compile_portable ~model_only:true
       ~model_name:"bad_model_only" unreachable_unsupported)
      .result
  with
  | Ok encoded ->
      require (not (Wire.has_unsupported (Wire.read encoded)))
        "--model-only left an unsupported node"
  | Error _ ->
      failwith "--model-only did not prune unreachable unsupported tuple function");

  (* 4. Strict left-to-right evaluation order when a later child emits into
        [pre] (1-col array, 1-row nested tuple, 2-row array, Indexed base vs
        index), and preservation of may-fail expressions (OOB Indexed, rejecting
        StanLib) in projection and size(). *)
  let collect_call_order stmts =
    let calls = ref [] in
    let rec expr (e : Expr.Typed.t) =
      Expr.Pattern.fold (fun () e -> expr e) () e.pattern;
      match e.pattern with
      | FunApp (UserDefined (fn, _), _) -> calls := fn :: !calls
      | FunApp (StanLib (fn, _), _)
        when fn = "normal_rng" || fn = "normal_lpdf" ->
          calls := fn :: !calls
      | _ -> () in
    let rec stmt (s : Stmt.Located.t) =
      Stmt.Pattern.fold (fun () e -> expr e) (fun () s -> stmt s) () s.pattern
    in
    List.iter stmt stmts;
    List.rev !calls in
  let order_model = {|
    functions {
      tuple(real,) f_rng() { return (normal_rng(0, 1),); }
      tuple(real, real) f2_rng() { return (normal_rng(0, 1), normal_rng(0, 1)); }
      int idx_rng() {
        real r = normal_rng(0, 1);
        return r > 0 ? 1 : 1;
      }
    }
    parameters { real x; }
    model { x ~ std_normal(); }
    generated quantities {
      array[2] tuple(real,) a1 = {(normal_rng(0, 1),), f_rng()};
      array[1] tuple(tuple(real, real),) a2 = {((normal_rng(0, 1), f_rng().1),)};
      array[2] tuple(real, real) a3 = {(normal_rng(0, 1), normal_rng(0, 1)), f2_rng()};
      real v1 = {(normal_rng(0, 1), 1.0), (2.0, 3.0)}[idx_rng()].1;
      real v2 = {(normal_rng(0, 1),), (2.0,)}[idx_rng()].1;
    }
  |} in
  let order_mir =
    match
      (Stanli_pipeline.compile_mir ~passes:Stanli_pipeline.No_passes
         ~model_name:"tuple_order_r1" order_model)
        .result
    with
    | Ok mir -> mir
    | Error _ -> failwith "tuple_order_r1 failed to compile" in
  let order_calls = collect_call_order order_mir.generate_quantities in
  let expected_order =
    [ "normal_rng"; "f_rng"
    ; "normal_rng"; "f_rng"
    ; "normal_rng"; "normal_rng"; "f2_rng"
    ; "normal_rng"; "idx_rng"
    ; "normal_rng"; "idx_rng" ] in
  require (order_calls = expected_order)
    ("tuple_order_r1 wrong call order: " ^ String.concat ", " order_calls);

  let may_fail_model = {|
    data { array[1] real y; }
    parameters { real x; }
    model {
      real a = (x, y[2]).1;
      real b = (x, normal_lpdf(0 | 0, -1)).1;
      for (el in {(x, y[2])}) {
        a += el.1;
      }
      for (el in {(x, normal_lpdf(0 | 0, -1))}) {
        b += el.1;
      }
      target += -0.5 * square(x) + 0.0 * (a + b);
    }
  |} in
  let count_indexed_y stmts =
    let n = ref 0 in
    let rec expr (e : Expr.Typed.t) =
      (match e.pattern with
      | Indexed ({pattern= Var "y"; _}, _) -> incr n
      | _ -> ());
      Expr.Pattern.fold (fun () e -> expr e) () e.pattern in
    let rec stmt (s : Stmt.Located.t) =
      Stmt.Pattern.fold (fun () e -> expr e) (fun () s -> stmt s) () s.pattern
    in
    List.iter stmt stmts;
    !n in
  let mf_mir =
    match
      (Stanli_pipeline.compile_mir ~passes:Stanli_pipeline.No_passes
         ~model_name:"tuple_may_fail" may_fail_model)
        .result
    with
    | Ok mir -> mir
    | Error (Stanli_pipeline.Internal_error m | Unsupported m) ->
        failwith ("tuple_may_fail failed: " ^ m)
    | Error (Stanli_pipeline.Frontend_error e) ->
        failwith
          ("tuple_may_fail frontend error: "
          ^ Fmt.str "%a"
              (Frontend.Errors.pp ~printed_filename:"tuple_may_fail"
                 ~code:may_fail_model)
              e) in
  require (count_indexed_y mf_mir.log_prob >= 2)
    "projection or size() dropped OOB indexed component";
  let mf_lpdf =
    List.length
      (List.filter (fun s -> s = "normal_lpdf")
         (collect_call_order mf_mir.log_prob)) in
  require (mf_lpdf >= 2)
    "projection or size() dropped rejecting normal_lpdf component";

  (* Verify OOB indexed reads and rejecting calls in discarded tuple/array
     components also survive Shipping (O1) dead-code elimination. *)
  let mf_opt_mir =
    match
      (Stanli_pipeline.compile_mir ~passes:Stanli_pipeline.Shipping
         ~model_name:"tuple_may_fail_o1" may_fail_model)
        .result
    with
    | Ok mir -> mir
    | Error (Stanli_pipeline.Internal_error m | Unsupported m) ->
        failwith ("tuple_may_fail_o1 failed: " ^ m)
    | Error (Stanli_pipeline.Frontend_error e) ->
        failwith
          ("tuple_may_fail_o1 frontend error: "
          ^ Fmt.str "%a"
              (Frontend.Errors.pp ~printed_filename:"tuple_may_fail_o1"
                 ~code:may_fail_model)
              e) in
  require (count_indexed_y mf_opt_mir.log_prob >= 2)
    "O1 DCE dropped OOB indexed component in projection or size()";
  let mf_opt_lpdf =
    List.length
      (List.filter (fun s -> s = "normal_lpdf")
         (collect_call_order mf_opt_mir.log_prob)) in
  require (mf_opt_lpdf >= 2)
    "O1 DCE dropped rejecting normal_lpdf component";
  (* A discarded scalar is evaluated into a plain scalar temporary; O1 keeps
     it because stanc3 knows an index can throw. No one-element array stands
     in for it. *)
  let one_element_arrays stmts =
    let n = ref 0 in
    let rec stmt (s : Stmt.Located.t) =
      (match s.pattern with
      | Decl {decl_type= Sized (SArray (_, {pattern= Lit (Int, "1"); _})); _} ->
          incr n
      | _ -> ());
      Stmt.Pattern.fold (fun () _ -> ()) (fun () s -> stmt s) () s.pattern in
    List.iter stmt stmts;
    !n in
  List.iter
    (fun (label, (mir : Program.Typed.t)) ->
      require (one_element_arrays mir.log_prob = 0)
        (label ^ ": a discarded scalar went into a one-element array"))
    [("O0", mf_mir); ("O1", mf_opt_mir)];

  (* Total math in a discarded component is not hoisted, while a call that
     can throw is. stanc3's Mir_utils decides both. *)
  let purity_model = {|
    parameters { real x; }
    model {
      real kept = (x, exp(x) + fmin(x, 1.0) + atan2(x, 2.0) + inv_logit(x)).1;
      real thrown = (x, Phi(x)).1;
      target += -0.5 * square(kept + thrown);
    }
  |} in
  List.iter
    (fun (label, passes) ->
      let mir =
        match
          (Stanli_pipeline.compile_mir ~passes ~model_name:"tuple_purity"
             purity_model)
            .result
        with
        | Ok mir -> mir
        | Error _ -> failwith (label ^ ": tuple_purity did not compile") in
      let count name =
        let n = ref 0 in
        let rec expr (e : Expr.Typed.t) =
          (match e.pattern with
          | FunApp (StanLib (called, _), _) when String.equal called name ->
              incr n
          | _ -> ());
          Expr.Pattern.fold (fun () e -> expr e) () e.pattern in
        let rec stmt (s : Stmt.Located.t) =
          Stmt.Pattern.fold (fun () e -> expr e) (fun () s -> stmt s) ()
            s.pattern in
        List.iter stmt mir.log_prob;
        !n in
      List.iter
        (fun name ->
          require (count name = 0)
            (label ^ ": total " ^ name ^ " in a discarded component was kept"))
        ["exp"; "fmin"; "atan2"; "inv_logit"];
      require (count "Phi" = 1)
        (label ^ ": Phi, which can throw, was not evaluated once");
      require (one_element_arrays mir.log_prob = 0)
        (label ^ ": tuple_purity used a one-element array"))
    [("O0", Stanli_pipeline.No_passes); ("O1", Stanli_pipeline.Shipping)];

  (* 5. Slice bounds left-to-right order (a[lo():hi()]), indexed assignment
        RHS-before-LHS order (a[idx()] = rhs().1 and a[idx().1] = rhs()),
        For loop dynamic upper bound (for (i in 1:cap(n).1)), and no hoisting
        for pure StanLib math ops (square(x)). *)
  let r2_order_model = {|
    functions {
      int lo_fn() { return 1; }
      int hi_fn() { return 2; }
      int idx_fn() { return 1; }
      tuple(int,) idx_tup() { return (1,); }
      real rhs_fn() { return 1.0; }
      tuple(real, real) rhs_tup() { return (1.0, 2.0); }
      tuple(int, int) cap_tup(int n) { return (n, n); }
    }
    parameters { real x; }
    model {
      array[3] real a = {1.0, 2.0, 3.0};
      array[2] real s = a[lo_fn():hi_fn()];
      a[idx_fn()] = rhs_tup().1;
      a[idx_tup().1] = rhs_fn();
      int n = 3;
      real acc = 0.0;
      for (i in 1:cap_tup(n).1) {
        n = 1;
        acc += i;
      }
      real pure_proj = (x, square(x)).1;
      target += -0.5 * square(pure_proj) + 0.0 * (s[1] + a[1] + acc);
    }
  |} in
  let r2_mir =
    match
      (Stanli_pipeline.compile_mir ~passes:Stanli_pipeline.No_passes
         ~model_name:"tuple_order_r2" r2_order_model)
        .result
    with
    | Ok mir -> mir
    | Error (Stanli_pipeline.Internal_error m | Unsupported m) ->
        failwith ("tuple_order_r2 failed: " ^ m)
    | Error (Stanli_pipeline.Frontend_error e) ->
        failwith
          ("tuple_order_r2 frontend error: "
          ^ Fmt.str "%a"
              (Frontend.Errors.pp ~printed_filename:"tuple_order_r2"
                 ~code:r2_order_model)
              e) in
  let r2_calls = collect_call_order r2_mir.log_prob in
  let pos_of fn =
    let rec go i = function
      | [] -> failwith ("missing call " ^ fn)
      | x :: xs -> if x = fn then i else go (i + 1) xs in
    go 0 r2_calls in
  require (pos_of "lo_fn" < pos_of "hi_fn")
    ("slice bounds wrong order: " ^ String.concat ", " r2_calls);
  require (pos_of "rhs_tup" < pos_of "idx_fn")
    ("indexed assignment a[idx()] = rhs().1 wrong order: "
    ^ String.concat ", " r2_calls);
  require (pos_of "rhs_fn" < pos_of "idx_tup")
    ("indexed assignment a[idx().1] = rhs() wrong order: "
    ^ String.concat ", " r2_calls);
  (* cap_tup must be called inside a While loop (re-evaluated each iteration),
     not hoisted before a For loop. *)
  let has_while_with_cap =
    let rec check_stmt (s : Stmt.Located.t) =
      match s.pattern with
      | While (_, body) ->
          List.mem "cap_tup" (collect_call_order [body])
      | _ ->
          Stmt.Pattern.fold (fun acc _ -> acc) (fun acc s -> acc || check_stmt s)
            false s.pattern in
    List.exists check_stmt r2_mir.log_prob in
  require has_while_with_cap
    "for (i in 1:cap_tup(n).1) did not re-evaluate cap_tup inside loop";
  (* Pure square(x) in (x, square(x)).1 must not be hoisted into a discarded
     1-element array temp. *)
  let count_square_stmts stmts =
    let n = ref 0 in
    let rec expr (e : Expr.Typed.t) =
      (match e.pattern with
      | FunApp (StanLib ("square", _), _) -> incr n
      | _ -> ());
      Expr.Pattern.fold (fun () e -> expr e) () e.pattern in
    let rec stmt (s : Stmt.Located.t) =
      Stmt.Pattern.fold (fun () e -> expr e) (fun () s -> stmt s) () s.pattern in
    List.iter stmt stmts;
    !n in
  require (count_square_stmts r2_mir.log_prob = 1)
    "pure square(x) in discarded tuple component was unnecessarily hoisted"

let streaming_encoder_edge_tests () =
  let loc = Location_span.empty in
  let meta ?(adlevel = UnsizedType.DataOnly) type_ =
    Expr.Typed.Meta.create ~type_ ~adlevel ~loc () in
  let mk_e ?adlevel pattern type_ : Expr.Typed.t =
    {pattern; meta= meta ?adlevel type_} in
  let mk_prog log_prob : Program.Typed.t =
    { Program.functions_block= []
    ; input_vars= []
    ; prepare_data= []
    ; log_prob
    ; generate_quantities= []
    ; transform_inits= []
    ; output_vars= []
    ; prog_name= "streaming_edge_test"
    ; prog_path= ""
    ; reverse_mode_log_prob= []
    ; unconstrain_array= [] } in
  let expect_invalid_arg label expected_prefix fn =
    match fn () with
    | _ -> failwith (label ^ ": expected Invalid_argument")
    | exception Invalid_argument msg ->
        require
          (String.length msg >= String.length expected_prefix
           && String.sub msg 0 (String.length expected_prefix) = expected_prefix)
          (label ^ ": unexpected Invalid_argument: " ^ msg) in

  (* 1. A tuple temporary declared in both arms of an IfElse is written in
        one pass, then arm first, each arm declaring the leaves in its own
        scope (an SList, since an arm takes one statement). *)
  let pair = UnsizedType.UTuple [UReal; UReal] in
  let tmp_decl : Stmt.Located.t =
    { pattern=
        Decl
          { decl_adtype= DataOnly
          ; decl_id= "tmp"
          ; decl_type= Unsized pair
          ; initialize= Uninit
          ; decl_annotations= [] }
    ; meta= loc } in
  let cond = mk_e (Lit (Int, "1")) UInt in
  let ifelse_prog =
    mk_prog
      [ { pattern= IfElse (cond, tmp_decl, Some tmp_decl)
        ; meta= loc } ] in
  let ifelse_wire = Wire.read (encode ifelse_prog) in
  (match List.nth ifelse_wire.procedures 1 with
  | [Wire.Body (k, arms)] when k = Portable_mir_tags.stmt_if_else ->
      let arm_decls =
        List.map
          (function
            | Wire.Body (bk, decls) when bk = Portable_mir_tags.stmt_s_list ->
                List.filter_map
                  (function Wire.Decl {id; _} -> Some id | _ -> None)
                  decls
            | _ -> failwith "an IfElse arm is not an SList")
          arms in
      require
        (arm_decls = [["tmp.1"; "tmp.2"]; ["tmp.1"; "tmp.2"]])
        "IfElse arms do not each declare the tuple's leaves"
  | _ -> failwith "the IfElse was not written as one statement");

  (* 2. Promotion with Unknown outer type still validates inner array depth. *)
  let rec nest_array n t =
    if n = 0 then t else nest_array (n - 1) (UnsizedType.UArray t) in
  let deep_var = mk_e (Var "x") (nest_array 256 UReal) in
  let promoted_deep =
    mk_e
      (Promotion (deep_var, UComplexVector, DataOnly))
      UComplexVector in
  expect_invalid_arg "promotion over depth-256 array"
    "portable MIR: unsized array nesting exceeds 255" (fun () ->
      ignore (encode (mk_prog [{pattern= TargetPE promoted_deep; meta= loc}])));

  (* 3. Failed array-of-tuples print layout still validates eligible leaves
        eagerly, regardless of sibling order. *)
  let bad_int = mk_e (Lit (Int, "2147483648")) UInt in
  let bad_inner_tuple = mk_e (Var "opaque") (UTuple [UReal; UReal]) in
  let arr_tuple_t1 = UnsizedType.UArray (UTuple [UInt; UTuple [UReal; UReal]]) in
  let arr_tuple_t2 = UnsizedType.UArray (UTuple [UTuple [UReal; UReal]; UInt]) in
  let print_stmt arg : Stmt.Located.t =
    { pattern= NRFunApp (CompilerInternal FnPrint, [arg])
    ; meta= loc } in
  let arg_bad_first =
    mk_e
      (FunApp (CompilerInternal FnMakeTuple, [bad_int; bad_inner_tuple]))
      arr_tuple_t1 in
  let arg_bad_second =
    mk_e
      (FunApp (CompilerInternal FnMakeTuple, [bad_inner_tuple; bad_int]))
      arr_tuple_t2 in
  expect_invalid_arg "failed tuple print layout (bad int first)"
    "portable MIR: invalid int32 literal 2147483648" (fun () ->
      ignore (encode (mk_prog [print_stmt arg_bad_first])));
  expect_invalid_arg "failed tuple print layout (bad int second)"
    "portable MIR: invalid int32 literal 2147483648" (fun () ->
      ignore (encode (mk_prog [print_stmt arg_bad_second])));

  (* 4. Deeply nested Blocks around a 128 KiB string do not copy quadratically. *)
  let big_str = mk_e (Lit (Str, String.make (128 * 1024) 'a')) UReal in
  let rec wrap_blocks n stmt : Stmt.Located.t =
    if n = 0 then stmt
    else wrap_blocks (n - 1) {pattern= Block [stmt]; meta= loc} in
  let deep_prog =
    mk_prog [wrap_blocks 128 (print_stmt big_str)] in
  Gc.compact ();
  let before = Gc.allocated_bytes () in
  let encoded = encode deep_prog in
  let after = Gc.allocated_bytes () in
  let alloc_bytes = after -. before in
  require (alloc_bytes <= 2.0 *. 1024.0 *. 1024.0)
    (Printf.sprintf
       "depth-128 nested blocks allocated %.2f MiB (> 2.00 MiB)"
       (alloc_bytes /. (1024.0 *. 1024.0)));
  require (String.length encoded > 128 * 1024)
    "depth-128 nested blocks encoded output unexpectedly short";

  (* 5. Depth-128 nested else-chain with tuple decl in every then and 128 KiB
        string in deepest else does not copy quadratically. *)
  let rec wrap_else_chain n leaf : Stmt.Located.t =
    if n = 0 then leaf
    else
      { pattern= IfElse (cond, tmp_decl, Some (wrap_else_chain (n - 1) leaf))
      ; meta= loc } in
  let deep_else_prog = mk_prog [wrap_else_chain 128 (print_stmt big_str)] in
  Gc.compact ();
  let before_else = Gc.allocated_bytes () in
  let encoded_else = encode deep_else_prog in
  let after_else = Gc.allocated_bytes () in
  let alloc_else = after_else -. before_else in
  require (alloc_else <= 2.5 *. 1024.0 *. 1024.0)
    (Printf.sprintf
       "depth-128 nested else-chain with tuple then allocated %.2f MiB (> 2.50 MiB)"
       (alloc_else /. (1024.0 *. 1024.0)));
  require (String.length encoded_else > 128 * 1024)
    "depth-128 nested else-chain encoded output unexpectedly short";

  (* 6. Depth-4096 nested then-chain of IfElse encodes in linear time. *)
  let skip_stmt : Stmt.Located.t = {pattern= Skip; meta= loc} in
  let rec wrap_then_chain n leaf : Stmt.Located.t =
    if n = 0 then leaf
    else
      { pattern= IfElse (cond, wrap_then_chain (n - 1) leaf, Some skip_stmt)
      ; meta= loc } in
  let deep_then_prog = mk_prog [wrap_then_chain 4096 skip_stmt] in
  let t0 = Sys.time () in
  let encoded_then = encode deep_then_prog in
  let dt = Sys.time () -. t0 in
  require (dt <= 0.25)
    (Printf.sprintf "depth-4096 nested then-chain took %.3fs (> 0.25s)" dt);
  require (String.length encoded_then > 0)
    "depth-4096 nested then-chain encoded output empty";

  (* 7. Imaginary literals raise Not_supported instead of becoming LitStr. *)
  let imag_lit = mk_e (Lit (Imaginary, "2")) UComplex in
  (match encode (mk_prog [print_stmt imag_lit]) with
  | _ -> failwith "imaginary literal print: expected Not_supported"
  | exception Stanli_ir.Not_supported msg ->
      require (String.length msg > 0) "imaginary literal error message empty");

  (* 8. Non-UTF-8 string literals raise Not_supported instead of Invalid_argument. *)
  let latin1_str = mk_e (Lit (Str, "caf\xe9")) UReal in
  match encode (mk_prog [print_stmt latin1_str]) with
  | _ -> failwith "non-UTF-8 string literal: expected Not_supported"
  | exception Stanli_ir.Not_supported msg ->
      require (String.length msg > 0) "non-UTF-8 error message empty"


(* The encoder names a tuple temporary's leaves after the temporary, with no
   renaming, so no two declarations in one scope may share a name. Calls in
   sibling branches and two calls in one scope, with and without stanc3's
   function inlining, which copies a function body once per call. *)
let tuple_leaf_scope_tests () =
  let code = {|
    functions {
      tuple(real, real) f(real x) { return (x, 2 * x); }
      real g(real x) {
        tuple(real, real) a = f(x);
        tuple(real, real) b = f(a.2);
        return a.1 + b.2;
      }
    }
    parameters { real x; }
    model {
      if (x > 0) {
        target += f(x).1 * f(x + 1).2;
      } else {
        target += f(-x).1 + f(x).2 + g(x);
      }
    }
  |} in
  let rec check_scope label stmts =
    let ids =
      List.filter_map (function Wire.Decl {id; _} -> Some id | _ -> None) stmts
      @ List.concat_map
          (function
            (* An SList is not a scope: its declarations belong to the
               enclosing one. *)
            | Wire.Body (bk, body) when bk = Portable_mir_tags.stmt_s_list ->
                List.filter_map
                  (function Wire.Decl {id; _} -> Some id | _ -> None)
                  body
            | _ -> [])
          stmts in
    require
      (List.length (List.sort_uniq compare ids) = List.length ids)
      (label ^ ": one scope declares a name twice: " ^ String.concat ", " ids);
    List.iter
      (function Wire.Body (_, body) -> check_scope label body | _ -> ())
      stmts in
  List.iter
    (fun (label, passes) ->
      match
        (Stanli_pipeline.compile_portable ~passes ~model_name:"leaf_scope" code)
          .result
      with
      | Ok encoded ->
          let program = Wire.read encoded in
          List.iter (check_scope label) program.procedures;
          List.iter (fun fn -> check_scope label fn.Wire.body) program.functions
      | Error _ -> failwith (label ^ ": the model did not compile"))
    [ ("O0", Stanli_pipeline.No_passes)
    ; ("O1", Stanli_pipeline.Shipping)
    ; ( "O1 with inlining"
      , Stanli_pipeline.Only
          {Stanli_pipeline.production_settings with function_inlining= true} )
    ]

(* The embedded and browser compilers compile many models in one process, so
   each compile resets the frontend's state: fresh names, includes, and the
   model name. A second compile of a model gives the same bytes after
   another model, and an include provider does not leak into the next
   compile. *)
let repeat_compile_test () =
  let model = {|
    functions {
      tuple(real, vector) f(real x, vector v) { return (x, v * x); }
    }
    data { int N; array[N] tuple(real, vector[2]) d; }
    parameters { array[2] tuple(real<lower=0>, vector[2]) p; }
    model {
      for (n in 1:N) target += f(p[1].1, d[n].2).1;
      for (i in 1:2) p[i].2 ~ normal(0, 1);
    }
    generated quantities { real y = normal_rng(p[1].1, 1); }
  |} in
  let first = compile_portable model in
  ignore (compile_portable (snd (List.nth o1_equivalence_models 1)));
  require (String.equal first (compile_portable model))
    "a second compile of the same model gave different bytes";
  let with_include =
    Stanli_pipeline.compile_portable ~model_name:"includes"
      ~include_source:
        (Frontend.Include_files.InMemory
           (Std.String.Map.of_list [("a.stan", "real x;")]))
      "parameters {\n#include a.stan\n}\nmodel { x ~ std_normal(); }" in
  require (Result.is_ok with_include.result) "an in-memory include failed";
  let without =
    Stanli_pipeline.compile_portable ~model_name:"includes"
      "parameters {\n#include a.stan\n}\nmodel { x ~ std_normal(); }" in
  require (Result.is_error without.result)
    "an include provider leaked into the next compile"

(* ---- stack safety, bound checks and model-only pruning ----------------- *)

let program_of log_prob functions_block : Program.Typed.t =
  { Program.functions_block
  ; input_vars= []
  ; prepare_data= []
  ; log_prob
  ; generate_quantities= []
  ; transform_inits= []
  ; output_vars= []
  ; prog_name= "regression_test"
  ; prog_path= ""
  ; reverse_mode_log_prob= []
  ; unconstrain_array= [] }

let fn_names (mir : Program.Typed.t) =
  List.map (fun (fn : _ Program.fun_def) -> fn.fdname) mir.functions_block

(* The [n]-branch chain [if (c) s_1 else if (c) s_2 ... else tail], built from
   the inside out without recursion. Each else arm is the bare IfElse when
   [blocks] is false, and the Block [IfElse] that stanc3 writes when it is
   true. *)
let else_if_chain ?(blocks = false) n ~branch ~tail =
  let loc = Location_span.empty in
  let cond : Expr.Typed.t =
    { pattern= Lit (Int, "1")
    ; meta= Expr.Typed.Meta.create ~type_:UInt ~adlevel:DataOnly ~loc () } in
  let rec build i (acc : Stmt.Located.t) =
    if i = 0 then acc
    else
      let else_arm : Stmt.Located.t =
        if blocks then {pattern= Block [acc]; meta= loc} else acc in
      build (i - 1)
        {pattern= IfElse (cond, branch i, Some else_arm); meta= loc} in
  build n tail

(* Run [f] with the OCaml stack capped at 256 KB, the budget that
   [node --stack-size=256] gives the JavaScript build. Native OCaml 5 grows
   its stack to 1 GB, so without the cap no test-sized chain overflows it. *)
let with_small_stack f =
  let saved = Gc.get () in
  Gc.set {saved with stack_limit= 32 * 1024};
  Fun.protect ~finally:(fun () -> Gc.set saved) f

let stack_safety_tests () =
  let loc = Location_span.empty in
  let real_lit : Expr.Typed.t =
    { pattern= Lit (Real, "1.0")
    ; meta= Expr.Typed.Meta.create ~type_:UReal ~adlevel:DataOnly ~loc () } in
  let skip : Stmt.Located.t = {pattern= Skip; meta= loc} in
  let call name : Stmt.Located.t =
    { pattern=
        TargetPE
          { pattern= FunApp (UserDefined (name, FnPlain), [real_lit])
          ; meta= Expr.Typed.Meta.create ~type_:UReal ~adlevel:DataOnly ~loc () }
    ; meta= loc } in
  let fundef name : Stmt.Located.t Program.fun_def =
    { fdrt= ReturnType UReal
    ; fdname= name
    ; fdsuffix= FnPlain
    ; fdargs= [(DataOnly, "x", UReal)]
    ; fdbody=
        Some
          { pattern=
              Return
                (Some
                   { pattern= Var "x"
                   ; meta=
                       Expr.Typed.Meta.create ~type_:UReal ~adlevel:DataOnly ~loc
                         () })
          ; meta= loc }
    ; fdloc= loc
    ; fdannotations= [] } in
  (* 1. Model-only pruning walks a chain far deeper than any stack allows for
        recursion, and still finds the call in the last else arm. *)
  let depth = 100_000 in
  List.iter
    (fun blocks ->
      let deep =
        program_of
          [else_if_chain ~blocks depth ~branch:(fun _ -> skip) ~tail:(call "f")]
          [fundef "f"; fundef "unused"] in
      let pruned =
        with_small_stack (fun () ->
            Stanli_pipeline.prune_portable_procedures deep) in
      require (fn_names pruned = ["f"])
        ("pruning a deep else-if chain kept "
        ^ String.concat ", " (fn_names pruned)))
    [false; true];
  (* 2. The encoder walks the chain iteratively as well. *)
  List.iter
    (fun blocks ->
      let deep =
        program_of [else_if_chain ~blocks depth ~branch:(fun _ -> skip) ~tail:skip] []
      in
      ignore (with_small_stack (fun () -> encode deep)))
    [false; true];
  (* 3. Each arm along a chain declares a tuple temporary's leaves under the
        temporary's own name, in the order the arms are written. *)
  let pair = UnsizedType.UTuple [UReal; UReal] in
  let tuple_decl : Stmt.Located.t =
    { pattern=
        Decl
          { decl_adtype= DataOnly
          ; decl_id= "tmp"
          ; decl_type= Unsized pair
          ; initialize= Uninit
          ; decl_annotations= [] }
    ; meta= loc } in
  let decl_names program =
    List.filter_map
      (function Wire.Decl {id; _} -> Some id | _ -> None)
      (Wire.all_stmts (Wire.read (encode program))) in
  let expected = List.concat (List.init 6 (fun _ -> ["tmp.1"; "tmp.2"])) in
  List.iter
    (fun blocks ->
      let chain =
        else_if_chain ~blocks 5
          ~branch:(fun _ -> tuple_decl)
          ~tail:{pattern= Block [tuple_decl]; meta= loc} in
      let names = decl_names (program_of [chain] []) in
      require (names = expected)
        ("else-if tuple-leaf names changed: " ^ String.concat ", " names))
    [false; true];
  (* 3b. The tuple split rewrites a chain far deeper than any stack allows
         for recursion, and splits the tuple in every branch, the last one
         included. *)
  let is_tuple_decl (s : Stmt.Located.t) =
    match s.pattern with
    | Decl {decl_type; _} -> (
        match Type.to_unsized decl_type with UTuple _ -> true | _ -> false)
    | _ -> false in
  List.iter
    (fun blocks ->
      let deep =
        program_of
          [else_if_chain ~blocks depth ~branch:(fun _ -> tuple_decl) ~tail:skip]
          [] in
      let split =
        with_small_stack (fun () -> Stanli_tuples.scalarize deep) in
      (* Follow the else arms down the chain, counting the branches whose
         then arm still declares a whole tuple. *)
      let rec walk seen whole (stmts : Stmt.Located.t list) =
        match stmts with
        | [{pattern= IfElse (_, then_arm, else_arm); _}]
         |[{pattern= Block [{pattern= IfElse (_, then_arm, else_arm); _}]; _}]
          -> (
            let whole =
              match then_arm.pattern with
              | Block body when List.exists is_tuple_decl body -> whole + 1
              | _ when is_tuple_decl then_arm -> whole + 1
              | _ -> whole in
            match else_arm with
            | Some arm -> walk (seen + 1) whole [arm]
            | None -> (seen + 1, whole))
        | _ -> (seen, whole) in
      let seen, whole = walk 0 0 split.log_prob in
      require (seen = depth && whole = 0)
        (Printf.sprintf
           "tuple split of a deep chain: %d of %d branches, %d tuples left"
           seen depth whole))
    [false; true];
  (* 4. A long chain compiled from source, on the stack that
        [node --stack-size=256] gives, gives the same bytes whether or not
        model-only pruning runs, since the model has no functions. With
        [tuple], each branch also declares [real u = (x, x).1], so the tuple
        split rewrites the whole chain. *)
  let chain_source ~tuple branches =
    let b = Buffer.create (branches * 60) in
    Buffer.add_string b "data { int k; }\nparameters { real x; }\nmodel {\n";
    for i = 1 to branches do
      Buffer.add_string b
        (Printf.sprintf "  %sif (k == %d) { %starget += %d * x; }\n"
           (if i = 1 then "" else "else ")
           i
           (if tuple then "real u = (x, x).1; target += u; " else "")
           i)
    done;
    Buffer.add_string b "  else target += -0.5 * square(x);\n}\n";
    Buffer.contents b in
  let portable ~model_only source =
    match
      (with_small_stack (fun () ->
           Stanli_pipeline.compile_portable ~model_only
             ~model_name:"else_if_chain" source))
        .result
    with
    | Ok encoded -> encoded
    | Error (Internal_error m | Unsupported m) ->
        failwith ("else-if chain did not compile: " ^ m)
    | Error (Frontend_error _) -> failwith "else-if chain did not parse" in
  List.iter
    (fun (tuple, branches) ->
      let source = chain_source ~tuple branches in
      let full = portable ~model_only:false source in
      require
        (String.equal full (portable ~model_only:true source))
        "model-only pruning changed the bytes of a model without functions";
      ignore (Wire.read full))
    [(false, 1_000); (true, 500)];
  (* 5. Every pass reports exceptions as errors; none escapes to the
        embedding caller. *)
  (match Stanli_pipeline.guard (fun () -> raise Stack_overflow) with
  | Error (Internal_error _) -> ()
  | _ -> failwith "guard let Stack_overflow escape");
  (match
     Stanli_pipeline.guard (fun () ->
         raise (Stanli_ir.Not_supported "a construct"))
   with
  | Error (Unsupported "a construct") -> ()
  | _ -> failwith "guard did not report Not_supported as Unsupported");
  (match Stanli_pipeline.guard (fun () -> 7) with
  | Ok 7 -> ()
  | _ -> failwith "guard changed a successful result")

(* Count the user-defined calls to [name] in [stmts]. *)
let count_user_calls name stmts =
  let n = ref 0 in
  let rec expr (e : Expr.Typed.t) =
    (match e.pattern with
    | FunApp (UserDefined (called, _), _) when String.equal called name -> incr n
    | _ -> ());
    Expr.Pattern.fold (fun () e -> expr e) () e.pattern in
  let rec stmt (s : Stmt.Located.t) =
    (match s.pattern with
    | NRFunApp (UserDefined (called, _), _) when String.equal called name ->
        incr n
    | NRFunApp (CompilerInternal internal, _) ->
        Internal_fun.fold (fun () e -> expr e) () internal
    | _ -> ());
    Stmt.Pattern.fold (fun () e -> expr e) (fun () s -> stmt s) () s.pattern
  in
  List.iter stmt stmts;
  !n

(* Every bound check in [stmts], as (transform, args). *)
let bound_checks stmts =
  let found = ref [] in
  let rec stmt (s : Stmt.Located.t) =
    (match s.pattern with
    | NRFunApp (CompilerInternal (FnCheck {trans; _}), args) ->
        found := (trans, args) :: !found
    | _ -> ());
    Stmt.Pattern.fold (fun () _ -> ()) (fun () s -> stmt s) () s.pattern in
  List.iter stmt stmts;
  List.rev !found

(* A scalar bound that calls a function runs once, as it does in CmdStan. A
   vector bound runs twice, again as in CmdStan's C++: once for stanc3's
   check_matching_dims statement and once for the check itself. *)
let bound_check_tests () =
  let model = {|
    functions {
      tuple(real, real) bound_lp(real x) {
        target += x;
        return (x - 1, x);
      }
      tuple(real, real) lo_lp(real x) {
        target += x;
        return (x - 2, x);
      }
      tuple(real, real) hi_lp(real x) {
        target += x;
        return (x + 2, x);
      }
      tuple(vector, real) vbound_lp(real x) {
        target += x;
        return (rep_vector(x - 1, 2), x);
      }
      tuple(real, real) bound_rng() {
        return (normal_rng(0, 1), 1.0);
      }
    }
    parameters { real x; }
    transformed parameters {
      real<lower=bound_lp(x).1> y = x;
      real<lower=lo_lp(x).1, upper=hi_lp(x).1> w = x;
      vector<lower=vbound_lp(x).1>[2] v = rep_vector(x, 2);
    }
    model { target += -0.5 * square(x); }
    generated quantities {
      real<lower=bound_rng().1> z = 100.0;
    }
  |} in
  List.iter
    (fun (label, passes) ->
      let mir =
        match
          (Stanli_pipeline.compile_mir ~passes ~model_name:"bound_checks" model)
            .result
        with
        | Ok mir -> mir
        | Error (Internal_error m | Unsupported m) ->
            failwith (label ^ ": bound-check model: " ^ m)
        | Error (Frontend_error e) ->
            failwith
              (label ^ ": bound-check model did not parse: "
              ^ Fmt.str "%a"
                  (Frontend.Errors.pp ~printed_filename:"bound_checks" ~code:model)
                  e) in
      List.iter
        (fun (section, stmts, name, expected) ->
          let n = count_user_calls name stmts in
          require (n = expected)
            (Printf.sprintf "%s: %s calls %s %d times, not %d" label section
               name n expected))
        [ ("log_prob", mir.log_prob, "vbound_lp", 2)
        ; ("generate_quantities", mir.generate_quantities, "vbound_lp", 2) ];
      List.iter
        (fun (section, stmts, name) ->
          let n = count_user_calls name stmts in
          require (n = 1)
            (Printf.sprintf "%s: %s calls %s %d times" label section name n))
        [ ("log_prob", mir.log_prob, "bound_lp")
        ; ("log_prob", mir.log_prob, "lo_lp")
        ; ("log_prob", mir.log_prob, "hi_lp")
        ; ("generate_quantities", mir.generate_quantities, "bound_lp")
        ; ("generate_quantities", mir.generate_quantities, "lo_lp")
        ; ("generate_quantities", mir.generate_quantities, "hi_lp")
        ; ("generate_quantities", mir.generate_quantities, "bound_rng") ];
      (* The bound that a check reports is the value that it compares. *)
      List.iter
        (fun (section, stmts) ->
          let checks = bound_checks stmts in
          require (checks <> []) (label ^ ": no bound checks in " ^ section);
          List.iter
            (fun ((trans : Expr.Typed.t Transformation.t), args) ->
              match (trans, args) with
              | (Lower b | Upper b), [arg] ->
                  let same =
                    Expr.Typed.equal arg b
                    ||
                    match arg.pattern with
                    | Indexed (base, _) -> Expr.Typed.equal base b
                    | _ -> false in
                  require same
                    (Fmt.str "%s: %s check compares %a but reports %a" label
                       section Expr.Typed.pp arg Expr.Typed.pp b)
              | _ -> ())
            checks)
        [ ("log_prob", mir.log_prob)
        ; ("generate_quantities", mir.generate_quantities) ])
    [("O0", Stanli_pipeline.No_passes); ("O1", Stanli_pipeline.Shipping)];
  (* The checks reach the wire with one call each. *)
  let program = Wire.read (compile_portable model) in
  require (not (Wire.has_unsupported program))
    "the bound-check model left an unsupported node"

let model_only_annotation_tests () =
  (* 1. A pullback named after a C++ keyword keeps its name, as its @vjp
        annotation spells it. *)
  let keyword_vjp = {|
    functions {
      real helper(real x) { return 2 * x; }
      real delete(real x, real y, real dy) { return dy * helper(x); }
      real unrelated(real x) { return x; }
      @vjp(delete)
      real myf(real x) { return x * x; }
    }
    parameters { real x; }
    model { target += myf(x); }
  |} in
  let pruned = fn_names (compile ~model_only:true keyword_vjp) in
  List.iter
    (fun name ->
      require (List.mem name pruned)
        ("model-only pruning lost " ^ name ^ ": " ^ String.concat ", " pruned))
    ["myf"; "delete"; "helper"];
  require
    (not (List.mem "unrelated" pruned))
    "model-only pruning kept an unused function";
  (match
     (Stanli_pipeline.compile_portable ~model_only:true ~model_name:"keyword_vjp"
        keyword_vjp)
       .result
   with
  | Ok encoded ->
      let program = Wire.read encoded in
      ignore (find_function program "delete")
  | Error _ -> failwith "the keyword @vjp model did not compile model-only");
  (* 2. @grad splits out a value-and-partials helper reached through the
        annotation alone. stanc3 writes [return helper(...).1;] as f's body,
        so drop that body to see the edge. *)
  let grad_model = {|
        functions {
          real scale(real x) { return 3 * x; }
          @grad
          real f(real x) { return with_grad(x * x, scale(x)); }
        }
        parameters { real x; }
        model { target += f(x); }
      |} in
  let mir = compile ~model_only:false grad_model in
  let vg =
    match
      List.find_opt
        (fun (fn : _ Program.fun_def) -> String.equal fn.fdname "f")
        mir.functions_block
    with
    | Some fn -> (
        match
          List.find_opt
            (fun (a : Middle.Annotation.t) -> String.equal a.name "grad")
            fn.fdannotations
        with
        | Some {args= [vg]; _} -> vg
        | _ -> failwith "f is missing its synthesized @grad(helper) annotation")
    | None -> failwith "the @grad model has no function f" in
  require (List.mem vg (fn_names mir))
    ("the @grad model has no function " ^ vg);
  let bodiless =
    { mir with
      functions_block=
        List.map
          (fun (fn : _ Program.fun_def) ->
            if String.equal fn.fdname "f" then {fn with fdbody= None} else fn)
          mir.functions_block } in
  let pruned = fn_names (Stanli_pipeline.prune_portable_procedures bodiless) in
  List.iter
    (fun name ->
      require (List.mem name pruned)
        ("@grad pruning lost " ^ name ^ ": " ^ String.concat ", " pruned))
    ["f"; vg; "scale"];
  ignore
    (Wire.read
       (match
          (Stanli_pipeline.compile_portable ~model_only:true
             ~model_name:"grad_test" grad_model)
            .result
        with
       | Ok encoded -> encoded
       | Error _ -> failwith "the @grad model did not compile model-only"))

let vectorize_bug_tests () =
  (* 1. target += f_lpdf(y, mu) with @vectorize inlines into a loop without
        synthesizing any dead container wrapper overload under default or
        model-only compilation, while still rejecting malformed calls. *)
  let target_model = {|
    functions {
      @vectorize
      real my_dist_lpdf(real y, real mu) {
        return -0.5 * square(y - mu);
      }
    }
    data { int<lower=0> N; vector[N] y; }
    parameters { vector[N] mu; }
    model { target += my_dist_lpdf(y | mu); }
  |} in
  List.iter
    (fun (label, passes, model_only) ->
      let mir = compile ~passes ~model_only target_model in
      let defs =
        List.filter
          (fun (fn : _ Program.fun_def) -> String.equal fn.fdname "my_dist_lpdf")
          mir.functions_block in
      require (List.length defs = 1)
        (Printf.sprintf "%s: expected 1 my_dist_lpdf def, got %d" label
           (List.length defs)))
    [ ("O1 full", Stanli_pipeline.Shipping, false)
    ; ("O1 model-only", Stanli_pipeline.Shipping, true)
    ; ("O0 full", Stanli_pipeline.No_passes, false)
    ; ("O0 model-only", Stanli_pipeline.No_passes, true) ];
  let expr_call_model = {|
    functions {
      @vectorize
      real my_dist_lpdf(real y, real mu) {
        return -0.5 * square(y - mu);
      }
    }
    data { int<lower=0> N; vector[N] y; }
    parameters { vector[N] mu; }
    model {
      real lp = my_dist_lpdf(y | mu);
      target += lp;
    }
  |} in
  let expr_mir = compile ~model_only:true expr_call_model in
  let expr_defs =
    List.filter
      (fun (fn : _ Program.fun_def) -> String.equal fn.fdname "my_dist_lpdf")
      expr_mir.functions_block in
  require (List.length expr_defs = 2)
    (Printf.sprintf
       "expression call should keep scalar + vector wrapper, got %d"
       (List.length expr_defs));
  (* Confirm rewrite_target still validates argument types via
     validate_call_types (throwing Not_supported instead of skipping checks). *)
  let loc = Location_span.empty in
  let mk_e pattern type_ adlevel : Expr.Typed.t =
    {pattern; meta= Expr.Typed.Meta.create ~type_ ~adlevel ~loc ()} in
  let mk_target_prog (fn : Stmt.Located.t Program.fun_def) args =
    let call =
      mk_e
        (FunApp
           (UserDefined (fn.fdname, fn.fdsuffix), args))
        UReal AutoDiffable in
    { Program.functions_block= [fn]
    ; input_vars= []
    ; prepare_data= []
    ; log_prob= [{pattern= TargetPE call; meta= loc}]
    ; generate_quantities= []
    ; transform_inits= []
    ; output_vars= []
    ; prog_name= "bad_vec_target"
    ; prog_path= ""
    ; reverse_mode_log_prob= []
    ; unconstrain_array= [] } in
  let expect_not_supported label prog =
    try
      ignore (Stanli_vectorize.expand prog);
      failwith (label ^ ": expected Stanli_ir.Not_supported")
    with Stanli_ir.Not_supported msg ->
      require (String.length msg > 0) (label ^ ": empty Not_supported message")
  in
  let dist_fn : Stmt.Located.t Program.fun_def =
    { fdrt= ReturnType UReal
    ; fdname= "bad_dist_lpdf"
    ; fdsuffix= Fun_kind.FnDist (Fun_kind.Density, Fun_kind.Normalized)
    ; fdargs= [(DataOnly, "y", UReal); (AutoDiffable, "mu", UReal)]
    ; fdannotations= [{name= "vectorize"; args= []; loc}]
    ; fdbody= Some {pattern= Return (Some (mk_e (Var "mu") UReal AutoDiffable)); meta= loc}
    ; fdloc= loc } in
  expect_not_supported "matrix target += @vectorize"
    (mk_target_prog dist_fn
       [ mk_e (Var "y") UMatrix DataOnly
       ; mk_e (Var "mu") UMatrix AutoDiffable ]);
  expect_not_supported "wrong arity target += @vectorize"
    (mk_target_prog dist_fn [mk_e (Var "y") UVector DataOnly]);
  let pmf_fn : Stmt.Located.t Program.fun_def =
    { fdrt= ReturnType UReal
    ; fdname= "bad_pmf_lpmf"
    ; fdsuffix= Fun_kind.FnDist (Fun_kind.Mass, Fun_kind.Normalized)
    ; fdargs= [(DataOnly, "y", UInt); (AutoDiffable, "p", UReal)]
    ; fdannotations= [{name= "vectorize"; args= []; loc}]
    ; fdbody= Some {pattern= Return (Some (mk_e (Var "p") UReal AutoDiffable)); meta= loc}
    ; fdloc= loc } in
  expect_not_supported "real vector for int arg target += @vectorize"
    (mk_target_prog pmf_fn
       [ mk_e (Var "y") UVector DataOnly
       ; mk_e (Var "p") UVector AutoDiffable ]);
  (* 2. --passes none --model-only prunes unreachable functions identically to
        --passes o1 --model-only, while retaining @vjp targets and transitive
        multi-dimensional @vectorize broadcast overloads. *)
  let prune_model = {|
    functions {
      real never_used(real x) { return x + 1.0; }
      @vectorize
      real never_used_vec(real x) { return exp(x); }
      @vectorize
      real scale_vec(real x) { return 2.0 * x; }
      real helper(real x) { return 3.0 * x; }
      real my_vjp(real x, real y, real dy) { return dy * helper(x); }
      @vjp(my_vjp)
      real my_fn(real x) { return x * x; }
    }
    data { array[2] vector[3] a; }
    parameters { real x; }
    model {
      array[2] vector[3] b = scale_vec(a);
      target += my_fn(x) + sum(b[1]);
    }
  |} in
  let o0_pruned =
    compile ~passes:Stanli_pipeline.No_passes ~model_only:true prune_model in
  let o1_pruned =
    compile ~passes:Stanli_pipeline.Shipping ~model_only:true prune_model in
  let o0_names = fn_names o0_pruned in
  let o1_names = fn_names o1_pruned in
  require
    (not (List.mem "never_used" o0_names)
    && not (List.mem "never_used_vec" o0_names))
    ("--passes none --model-only kept unreachable functions: "
    ^ String.concat ", " o0_names);
  require (o0_names = o1_names)
    (Printf.sprintf
       "--passes none --model-only [%s] != --passes o1 --model-only [%s]"
       (String.concat ", " o0_names)
       (String.concat ", " o1_names));
  List.iter
    (fun name ->
      require (List.mem name o0_names)
        ("--passes none --model-only lost " ^ name))
    ["my_fn"; "my_vjp"; "helper"; "scale_vec"];
  let scale_defs =
    List.filter
      (fun (fn : _ Program.fun_def) -> String.equal fn.fdname "scale_vec")
      o0_pruned.functions_block in
  require (List.length scale_defs = 3)
    (Printf.sprintf
       "expected scalar + vector + array[vector] scale_vec overloads, got %d"
       (List.length scale_defs));
  (* 3. @vectorize + 5,000-branch else-if chain succeeds under with_small_stack
        and visits the deepest branch to synthesize the wrapper overload. *)
  let loc = Location_span.empty in
  let mk_e pattern type_ adlevel : Expr.Typed.t =
    {pattern; meta= Expr.Typed.Meta.create ~type_ ~adlevel ~loc ()} in
  let vec_fn : Stmt.Located.t Program.fun_def =
    { fdrt= ReturnType UReal
    ; fdname= "deep_vec"
    ; fdsuffix= Fun_kind.FnPlain
    ; fdargs= [(DataOnly, "x", UReal)]
    ; fdannotations= [{name= "vectorize"; args= []; loc}]
    ; fdbody= Some {pattern= Return (Some (mk_e (Var "x") UReal DataOnly)); meta= loc}
    ; fdloc= loc } in
  let cond_e =
    mk_e
      (FunApp
         ( Operator Operator.Equals
         , [mk_e (Var "k") UInt DataOnly; mk_e (Lit (Int, "1")) UInt DataOnly] ))
      UInt DataOnly in
  let skip : Stmt.Located.t = {pattern= Skip; meta= loc} in
  let deep_call : Stmt.Located.t =
    let call =
      mk_e
        (FunApp
           ( UserDefined ("deep_vec", Fun_kind.FnPlain)
           , [mk_e (Var "v") UVector DataOnly] ))
        UVector DataOnly in
    { pattern=
        Assignment ((LVariable "out", []), UVector, call)
    ; meta= loc } in
  let chain = ref deep_call in
  for _ = 1 to 5_000 do
    chain := {pattern= IfElse (cond_e, skip, Some !chain); meta= loc}
  done;
  let deep_prog : Program.Typed.t =
    { Program.functions_block= [vec_fn]
    ; input_vars= []
    ; prepare_data= []
    ; log_prob= [!chain]
    ; generate_quantities= []
    ; transform_inits= []
    ; output_vars= []
    ; prog_name= "deep_vectorize_chain"
    ; prog_path= ""
    ; reverse_mode_log_prob= []
    ; unconstrain_array= [] } in
  let expanded =
    with_small_stack (fun () -> Stanli_vectorize.expand deep_prog) in
  let deep_defs =
    List.filter
      (fun (fn : _ Program.fun_def) -> String.equal fn.fdname "deep_vec")
      expanded.functions_block in
  require (List.length deep_defs = 2)
    (Printf.sprintf
       "5,000-branch @vectorize chain should emit scalar + vector wrapper, got %d"
       (List.length deep_defs))

let compiler_internal_eval_order_test () =
  let loc = Location_span.empty in
  let mk_e pattern type_ adlevel : Expr.Typed.t =
    {pattern; meta= Expr.Typed.Meta.create ~type_ ~adlevel ~loc ()} in
  let bump_call =
    mk_e
      (FunApp (UserDefined ("bump_lp", FnTarget), [mk_e (Var "x") UReal AutoDiffable]))
      UReal AutoDiffable in
  let pair_call =
    mk_e
      (FunApp (UserDefined ("make_pair", FnPlain), [mk_e (Var "x") UReal AutoDiffable]))
      (UTuple [UReal; UReal]) (TupleAD [AutoDiffable; AutoDiffable]) in
  let proj = mk_e (TupleProjection (pair_call, 1)) UReal AutoDiffable in
  let nr_stmt : Stmt.Located.t =
    { pattern= NRFunApp (CompilerInternal FnValidateSize, [bump_call; proj])
    ; meta= loc } in
  let mir : Program.Typed.t =
    { Program.functions_block= []
    ; input_vars= []
    ; prepare_data= []
    ; log_prob= [nr_stmt]
    ; generate_quantities= []
    ; transform_inits= []
    ; output_vars= []
    ; prog_name= "ci_eval_order"
    ; prog_path= ""
    ; reverse_mode_log_prob= []
    ; unconstrain_array= [] } in
  let split = Stanli_tuples.scalarize mir in
  let calls = ref [] in
  let rec visit_expr (e : Expr.Typed.t) =
    Expr.Pattern.fold (fun () child -> visit_expr child) () e.pattern;
    match e.pattern with
    | FunApp (UserDefined (name, _), _) -> calls := name :: !calls
    | _ -> () in
  let rec visit_stmt (s : Stmt.Located.t) =
    match s.pattern with
    | NRFunApp (_, args) -> List.iter visit_expr args
    | _ ->
        Stmt.Pattern.fold
          (fun () e -> visit_expr e)
          (fun () child -> visit_stmt child)
          () s.pattern in
  List.iter visit_stmt split.log_prob;
  match List.rev !calls with
  | ["bump_lp"; "make_pair"] -> ()
  | seen ->
      failwith
        ("CompilerInternal eval order drifted; expected [bump_lp; make_pair], got ["
        ^ String.concat "; " seen ^ "]")

let () =
  vjp_tests ();
  pass_override_tests ();
  tuple_wire_tests ();
  tuple_print_test ();
  tuple_print_source_test ();
  split_overload_test ();
  tuple_phase_a_tests ();
  tuple_correctness_tests ();
  compiler_internal_eval_order_test ();
  streaming_encoder_edge_tests ();
  tuple_leaf_scope_tests ();
  repeat_compile_test ();
  stack_safety_tests ();
  bound_check_tests ();
  model_only_annotation_tests ();
  vectorize_bug_tests ()
