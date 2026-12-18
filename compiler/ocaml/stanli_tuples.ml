(* Split tuples into one variable per leaf before the dataflow passes run, so
   copy propagation and loop vectorization see ordinary variables.

   A tuple variable becomes one variable per leaf, depth first, and an array
   of tuples becomes one array per leaf: `array[N] tuple(real, vector[2]) p`
   is `p.1`, an array[N] real, and `p.2`, an array[N] vector[2], so
   `p[i].2[j]` is `p.2[i, j]`. A dot cannot occur in a Stan identifier, so
   leaf names cannot collide with the program's own names, and temporaries
   are named `tuple.tmpN`, which no leaf name can spell. Nothing reads
   structure back out of these names.

   What remains tuple-typed afterwards:
   - a call returning a tuple that was not inlined is bound once to a
     temporary of the flat leaf tuple type and read only through `tmp.k`;
   - a function returning a tuple returns the flat leaf tuple;
   - an array of tuples printed by print, reject or fatal_error is passed as
     `FnMakeTuple` of its leaf arrays, typed as the original array of tuples;
   - input_vars and output_vars, which keep their declared types;
   - a statement the pass cannot rewrite that names no split tuple, such as
     one over a tuple of complex values, left as it was for the runtime to
     refuse. One naming a split tuple raises Portable_mir.Not_supported. *)

open Middle

type expr = Expr.Typed.t
type stmt = Stmt.Located.t

exception Unsupported of string

let unsupported what = raise (Unsupported what)

type 'a tree = Leaf of 'a | Node of 'a tree list

let rec leaves = function
  | Leaf x -> [x]
  | Node parts -> List.concat_map leaves parts

let rec map_tree f = function
  | Leaf x -> Leaf (f x)
  | Node parts -> Node (List.map (map_tree f) parts)

let rec zip_tree a b =
  match (a, b) with
  | Leaf x, Leaf y -> Leaf (x, y)
  | Node xs, Node ys when List.length xs = List.length ys ->
      Node (List.map2 zip_tree xs ys)
  | _ -> unsupported "tuple values of different shapes"

(* Replace the leaves of a tree, in order, from a list. *)
let refill tree values =
  let rest = ref values in
  let tree =
    map_tree
      (fun _ ->
        match !rest with
        | x :: tail ->
            rest := tail;
            x
        | [] -> unsupported "tuple values of different shapes")
      tree in
  tree

(* ---- types ------------------------------------------------------------- *)

let is_tuple t = UnsizedType.contains_tuple t
let is_tuple_expr (e : expr) = is_tuple e.meta.type_

let rec wrap_array depth t =
  if depth = 0 then t else UnsizedType.UArray (wrap_array (depth - 1) t)

let rec type_tree ?(depth = 0) (t : UnsizedType.t) =
  if not (is_tuple t) then Leaf (wrap_array depth t)
  else
    match t with
    | UArray inner -> type_tree ~depth:(depth + 1) inner
    | UTuple parts -> Node (List.map (type_tree ~depth) parts)
    | _ -> unsupported "tuple type"

let rec scalar_ad = function
  | UnsizedType.TupleAD levels ->
      if List.exists (fun l -> scalar_ad l = UnsizedType.AutoDiffable) levels
      then UnsizedType.AutoDiffable
      else DataOnly
  | level -> level

let rec ad_tree (ad : UnsizedType.autodifftype) (t : UnsizedType.t) =
  if not (is_tuple t) then Leaf (scalar_ad ad)
  else
    match (t, ad) with
    | UArray inner, _ -> ad_tree ad inner
    | UTuple parts, TupleAD levels when List.length levels = List.length parts
      ->
        Node (List.map2 ad_tree levels parts)
    | UTuple parts, _ -> Node (List.map (ad_tree ad) parts)
    | _ -> unsupported "tuple type"

(* The leaf paths, as component numbers from 1. *)
let rec path_tree ?(path = []) (t : UnsizedType.t) =
  if not (is_tuple t) then Leaf (List.rev path)
  else
    match t with
    | UArray inner -> path_tree ~path inner
    | UTuple parts ->
        Node (List.mapi (fun k part -> path_tree ~path:((k + 1) :: path) part) parts)
    | _ -> unsupported "tuple type"

let name_tree base t = map_tree (Portable_mir.tuple_leaf_name base) (path_tree t)
let flat_type t =
  match leaves (type_tree t) with
  | [leaf_t] -> leaf_t
  | parts -> UnsizedType.UTuple parts

let flat_ad ad t =
  match leaves (ad_tree ad t) with
  | [leaf_ad] -> leaf_ad
  | levels -> UnsizedType.TupleAD levels

let rec flat_fun_type (t : UnsizedType.t) =
  match t with
  | UFun (args, rt, suffix, mem) ->
      let args =
        List.concat_map
          (fun (ad, t) ->
            if is_tuple t then leaves (zip_tree (ad_tree ad t) (type_tree t))
            else [(ad, flat_fun_type t)])
          args in
      let rt =
        match rt with
        | UnsizedType.ReturnType t when is_tuple t ->
            UnsizedType.ReturnType (flat_type t)
        | rt -> rt in
      UnsizedType.UFun (args, rt, suffix, mem)
  | UArray inner -> UArray (flat_fun_type inner)
  | t -> t

let wrap_sized dims st =
  List.fold_right (fun dim inner -> SizedType.SArray (inner, dim)) dims st

let rec sized_tree ?(dims = []) (st : expr SizedType.t) =
  if not (SizedType.contains_tuple st) then Leaf (wrap_sized dims st)
  else
    match st with
    | SArray (inner, dim) -> sized_tree ~dims:(dims @ [dim]) inner
    | STuple parts -> Node (List.map (sized_tree ~dims) parts)
    | _ -> unsupported "tuple type"

(* ---- expressions ------------------------------------------------------- *)

let mk pattern type_ adlevel loc : expr =
  {pattern; meta= Expr.Typed.Meta.create ~type_ ~adlevel ~loc ()}

let variable name type_ adlevel loc = mk (Var name) type_ adlevel loc
let one = Expr.Helpers.int 1
let zero = Expr.Helpers.int 0

let rec exists_expr p (e : expr) =
  p e || Expr.Pattern.fold (fun found e -> found || exists_expr p e) false e.pattern

let is_scalar_type = function
  | UnsizedType.UInt | UReal | UComplex -> true
  | _ -> false

let is_pure_operator op args =
  match op with
  | Operator.Plus | PPlus | Minus | PMinus | Times | Or | And
   |Equals | NEquals | Less | Leq | Greater | Geq | PNot ->
      List.for_all (fun (a : expr) -> is_scalar_type a.meta.type_) args
  | Divide | IntDivide | Modulo | LDivide | EltTimes | EltDivide | Pow | EltPow
   |Transpose ->
      false

let is_pure_internal = function
  | Internal_fun.FnLength | FnMakeArray | FnMakeTuple | FnMakeRowVec | FnNegInf
   |FnNaN | FnDeepCopy | FnToRef | FnReturnSoA _ ->
      true
  | FnReadData | FnReadDeserializer | FnReadParam _ | FnWriteParam _
   |FnValidateSize | FnValidateSizePositive | FnValidateSizeUnitVector
   |FnCheck _ | FnPrint | FnReject | FnFatalError | FnResizeToMatch
   |FnReadWriteEventsOpenCL _ ->
      false

(* True when evaluating [e] can have an observable effect: RNG draws, target or
   jacobian updates, printing, user-defined calls, bounds-checked indexing, or
   library/operator calls that may reject or throw. Pure variables, literals,
   and total scalar arithmetic return false. Recurses into TernaryIf/EAnd/EOr
   so callers hoist the whole conditional rather than pulling work out of a
   branch. *)
let is_pure_stanlib name suffix args =
  match (suffix, name) with
  | ( Fun_kind.FnPlain
    , ( "square" | "abs" | "fabs" | "exp" | "exp2" | "expm1" | "sin" | "cos"
      | "sinh" | "cosh" | "tanh" | "atan" | "erf" | "erfc" | "inv_logit"
      | "cbrt" | "floor" | "ceil" | "round" | "trunc" ) ) ->
      List.for_all
        (fun (a : expr) ->
          match a.meta.type_ with UnsizedType.UInt | UReal -> true | _ -> false)
        args
  | _ -> false

let has_observable_effect =
  exists_expr (fun e ->
      match e.pattern with
      | Indexed _ -> true
      | FunApp (UserDefined _, _) -> true
      | FunApp (StanLib (name, suffix), args) ->
          not (is_pure_stanlib name suffix args)
      | FunApp (Operator op, args) -> not (is_pure_operator op args)
      | FunApp (CompilerInternal internal, _) -> not (is_pure_internal internal)
      | Var _ | Lit _ | TupleProjection _ | TernaryIf _ | EAnd _ | EOr _
       |Promotion _ ->
          false)

let mentions names =
  exists_expr (fun e ->
      match e.pattern with Var name -> List.mem name names | _ -> false)

let all_single = List.for_all (function Index.Single _ -> true | _ -> false)

(* `leaf[indices]`, joining a single-indexed leaf's index list, since
   `a[i][j]` is `a[i, j]` then. *)
let index_leaf (leaf : expr) indices type_ adlevel =
  if List.is_empty indices then {leaf with meta= {leaf.meta with type_; adlevel}}
  else
    let pattern =
      match leaf.pattern with
      | Indexed (base, first) when all_single first ->
          Expr.Pattern.Indexed (base, first @ indices)
      | _ -> Indexed (leaf, indices) in
    mk pattern type_ adlevel leaf.meta.loc

(* Statements an expression needs first, in order. *)
type pre = stmt list ref

let emit (pre : pre) stmt = pre := stmt :: !pre
let append_pre (dst : pre) (src : stmt list) = dst := src @ !dst
let stmt loc pattern : stmt = {pattern; meta= loc}

(* Per-run mutable state passed explicitly through the pass so no state is
   retained globally and independent namespaces number temporaries cleanly. *)
type state =
  { mutable counter: int
  ; temporaries: (string, unit) Hashtbl.t
  ; mutable scopes: (string, expr tree option) Hashtbl.t list }

let make_state ?(counter = 0) ?(temporaries = Hashtbl.create 16) ?(scopes = [])
    () =
  {counter; temporaries; scopes}

let fresh state =
  state.counter <- state.counter + 1;
  "tuple.tmp" ^ string_of_int state.counter

let declare state pre loc name adlevel type_ =
  Hashtbl.replace state.temporaries name ();
  emit pre
    (stmt loc
       (Decl
          { decl_adtype= adlevel
          ; decl_id= name
          ; decl_type= Unsized type_
          ; initialize= Uninit
          ; decl_annotations= [] }))

let assign loc name indices type_ rhs : stmt =
  stmt loc (Assignment ((LVariable name, indices), type_, rhs))

(* Evaluate a non-tuple expression once, into a temporary. *)
let copy state pre (e : expr) =
  let name = fresh state in
  declare state pre e.meta.loc name e.meta.adlevel e.meta.type_;
  emit pre (assign e.meta.loc name [] e.meta.type_ e);
  variable name e.meta.type_ e.meta.adlevel e.meta.loc

let hoist state pre (e : expr) =
  match e.pattern with Var _ | Lit _ -> e | _ -> copy state pre e

let map_index_ltr f = function
  | Index.All -> Index.All
  | Single i -> Single (f i)
  | Upfrom i -> Upfrom (f i)
  | Between (l, u) ->
      let l' = f l in
      let u' = f u in
      Between (l', u')
  | MultiIndex i -> MultiIndex (f i)

let hoist_observable_expr state pre (e : expr) =
  if has_observable_effect e then hoist state pre e else e

let hoist_observable_index state pre (index : expr Index.t) =
  map_index_ltr (hoist_observable_expr state pre) index

(* Hoist every observable-effect leaf in left-to-right tree order into [pre],
   leaving pure leaves and already-hoisted variables untouched. *)
let hoist_observable state pre tree =
  map_tree (hoist_observable_expr state pre) tree

let scalar_sized_type = function
  | UnsizedType.UInt -> Some SizedType.SInt
  | UReal -> Some SReal
  | UComplex -> Some SComplex
  | _ -> None

let mentions_temporary state =
  exists_expr (fun e ->
      match e.pattern with
      | Var name -> Hashtbl.mem state.temporaries name
      | _ -> false)

(* Evaluate a discarded leaf for its observable effects (bounds checks, domain
   checks, RNG/target updates). For scalar types, stanc3 O1 dead-code
   elimination drops unindexed assignments to unread temporaries when it does
   not recognize the RHS as throwing (notably [Indexed] reads). Storing into a
   1-element array sets [lvalue_has_index] so O1 DCE preserves the evaluation
   (and keeps any referenced hoisted temporary live), while containers already
   have [type_has_size = true]. *)
let discard_observable_expr state pre (e : expr) =
  if not (has_observable_effect e || mentions_temporary state e) then e
  else
    match scalar_sized_type e.meta.type_ with
    | Some st ->
        let name = fresh state in
        Hashtbl.replace state.temporaries name ();
        emit pre
          (stmt e.meta.loc
             (Decl
                { decl_adtype= e.meta.adlevel
                ; decl_id= name
                ; decl_type= Sized (SArray (st, one))
                ; initialize= Uninit
                ; decl_annotations= [] }));
        emit pre
          (assign e.meta.loc name [Index.Single one] e.meta.type_ e);
        e
    | None -> copy state pre e

let discard_observable state pre tree =
  map_tree (discard_observable_expr state pre) tree

(* Evaluate [items] left-to-right, each into its own local [pre_i]. If any
   strictly later item emits into its [pre_j], hoist every observable-effect
   expression in earlier items into their own [pre_i] before flushing
   [pre_0; ...; pre_{n-1}] into [pre] in strict left-to-right order. When
   [hoist_all] is true, hoist observable-effect expressions in all items (e.g.
   before transposing or discarding sibling components). *)
let eval_ordered ?(hoist_all = false) ~hoist_item (pre : pre) items eval =
  let evaluated =
    List.map
      (fun item ->
        let local = ref [] in
        let value = eval local item in
        (value, local))
      items in
  let _, with_flags =
    List.fold_right
      (fun (value, local) (later_has_pre, acc) ->
        let need_hoist = hoist_all || later_has_pre in
        let has_pre = later_has_pre || not (List.is_empty !local) in
        (has_pre, (value, local, need_hoist) :: acc))
      evaluated (false, []) in
  List.map
    (fun (value, local, need_hoist) ->
      let value = if need_hoist then hoist_item local value else value in
      append_pre pre !local;
      value)
    with_flags

let index_list_has_effect indices =
  List.exists
    (Index.fold (fun acc i -> acc || has_observable_effect i) false)
    indices

(* ---- scopes ------------------------------------------------------------ *)

(* A name bound to its leaf variables, or to None when it is not a tuple (or
   a tuple left unsplit) in this scope. *)
let lookup state name =
  let rec go = function
    | [] -> None
    | scope :: rest -> (
        match Hashtbl.find_opt scope name with
        | Some binding -> binding
        | None -> go rest) in
  go state.scopes

let bind state name binding =
  match state.scopes with
  | scope :: _ -> Hashtbl.replace scope name binding
  | [] -> ()

let scoped state f =
  state.scopes <- Hashtbl.create 8 :: state.scopes;
  Fun.protect ~finally:(fun () -> state.scopes <- List.tl state.scopes) f

(* Bind a tuple name to its leaves; returns (name, type, adlevel) per leaf. *)
let bind_tuple state name (t : UnsizedType.t) ad loc =
  let names = name_tree name t in
  let types = type_tree t in
  let ads = ad_tree ad t in
  let triples =
    map_tree
      (fun ((n, ty), a) -> (n, ty, a))
      (zip_tree (zip_tree names types) ads) in
  bind state name (Some (map_tree (fun (n, ty, a) -> variable n ty a loc) triples));
  leaves triples

(* ---- expression rewriting --------------------------------------------- *)

let higher_order args =
  List.exists
    (fun (a : expr) ->
      match a.meta.type_ with UFun _ -> true | _ -> false)
    args

let make_tuple (parts : expr list) type_ adlevel loc =
  mk (FunApp (CompilerInternal FnMakeTuple, parts)) type_ adlevel loc

let rec nth_path tree = function
  | [] -> tree
  | k :: rest -> (
      match tree with
      | Node parts when k >= 1 && k <= List.length parts ->
          nth_path (List.nth parts (k - 1)) rest
      | _ -> unsupported "tuple projection")

(* A non-tuple expression with every tuple inside it gone. *)
let rec rewrite state (pre : pre) (e : expr) : expr =
  if is_tuple_expr e then unsupported "a tuple value in this position";
  let meta = e.meta in
  match e.pattern with
  | Var _ -> (
      match meta.type_ with
      | UFun _ -> {e with meta= {meta with type_= flat_fun_type meta.type_}}
      | _ -> e)
  | Lit _ -> e
  | TupleProjection (inner, k) -> (
      match project state pre inner k with
      | Leaf leaf -> {leaf with meta= {leaf.meta with type_= meta.type_}}
      | Node _ -> unsupported "tuple projection")
  | Indexed (base, indices) -> (
      let projected =
        match base.pattern with TupleProjection _ -> true | _ -> false in
      let pre_base = ref [] in
      let base' = rewrite state pre_base base in
      let pre_idxs = ref [] in
      let indices' = rewrite_indices state pre_idxs indices in
      let base' =
        if not (List.is_empty !pre_idxs) then
          hoist_observable_expr state pre_base base'
        else base' in
      append_pre pre !pre_base;
      append_pre pre !pre_idxs;
      match base'.pattern with
      | Indexed (root, first) when projected && all_single first ->
          {e with pattern= Indexed (root, first @ indices')}
      | _ -> {e with pattern= Indexed (base', indices')})
  | FunApp (kind, args) -> rewrite_call state pre e kind args
  | TernaryIf (cond, a, b) ->
      let cond' = rewrite state pre cond in
      let pre_a = ref [] and pre_b = ref [] in
      let a' = rewrite state pre_a a in
      let b' = rewrite state pre_b b in
      if List.is_empty !pre_a && List.is_empty !pre_b then
        {e with pattern= TernaryIf (cond', a', b')}
      else
        (* Each branch's statements run only when it is taken. *)
        let name = fresh state in
        declare state pre meta.loc name meta.adlevel meta.type_;
        let arm p v =
          stmt meta.loc (Block (List.rev (assign meta.loc name [] meta.type_ v :: !p)))
        in
        emit pre (stmt meta.loc (IfElse (cond', arm pre_a a', Some (arm pre_b b'))));
        variable name meta.type_ meta.adlevel meta.loc
  | EAnd (a, b) | EOr (a, b) ->
      let a' = rewrite state pre a in
      let pre_b = ref [] in
      let b' = rewrite state pre_b b in
      let is_and = match e.pattern with EAnd _ -> true | _ -> false in
      if List.is_empty !pre_b then
        {e with pattern= (if is_and then EAnd (a', b') else EOr (a', b'))}
      else
        (* The right side's statements run only when it is evaluated. *)
        let name = fresh state in
        declare state pre meta.loc name DataOnly UInt;
        let set v = assign meta.loc name [] UInt v in
        let right =
          stmt meta.loc
            (Block
               (List.rev !pre_b
               @ [stmt meta.loc (IfElse (b', set one, None))])) in
        emit pre (set zero);
        if is_and then emit pre (stmt meta.loc (IfElse (a', right, None)))
        else emit pre (stmt meta.loc (IfElse (a', set one, Some right)));
        variable name UInt DataOnly meta.loc
  | Promotion (inner, ut, ad) ->
      {e with pattern= Promotion (rewrite state pre inner, ut, ad)}

and rewrite_indices state pre indices =
  eval_ordered ~hoist_item:(hoist_observable_index state) pre indices
    (fun local (index : expr Index.t) ->
      match index with
      | All -> Index.All
      | Single i -> Single (rewrite state local i)
      | Upfrom i -> Upfrom (rewrite state local i)
      | Between (l, u) -> (
          match
            eval_ordered ~hoist_item:(hoist_observable_expr state) local [l; u]
              (fun p x -> rewrite state p x)
          with
          | [l'; u'] -> Between (l', u')
          | _ -> assert false)
      | MultiIndex i -> MultiIndex (rewrite state local i))

(* Arguments of a call, each tuple argument spread into its leaves. *)
and spread state pre args =
  eval_ordered ~hoist_item:(hoist_observable state) pre args
    (fun local (a : expr) ->
      if is_tuple_expr a then value_of state local a
      else Leaf (rewrite state local a))
  |> List.concat_map leaves

and rewrite_call state pre (e : expr) kind args =
  let has_tuple_arg = List.exists is_tuple_expr args in
  let kind' =
    match kind with
    | Fun_kind.CompilerInternal internal ->
        Fun_kind.CompilerInternal (Internal_fun.map (rewrite state pre) internal)
    | kind -> kind in
  match kind with
  | (CompilerInternal FnLength | StanLib ("size", _)) when has_tuple_arg -> (
      (* An array of tuples is as long as each of its leaves; preserve
         observable leaves in the discarded tail so side effects and errors
         survive O1 dead-code elimination. *)
      match args with
      | [a] -> (
          let tree = value_of state pre a in
          match leaves tree with
          | first :: rest ->
              let pre_rest = ref [] in
              List.iter
                (fun leaf -> ignore (discard_observable_expr state pre_rest leaf))
                rest;
              let first =
                if not (List.is_empty !pre_rest) then
                  hoist_observable_expr state pre first
                else first in
              append_pre pre !pre_rest;
              {e with pattern= FunApp (kind', [first])}
          | [] -> unsupported "empty tuple")
      | _ -> unsupported "size of a tuple")
  | UserDefined _ -> {e with pattern= FunApp (kind', spread state pre args)}
  | StanLib _ when has_tuple_arg && higher_order args ->
      {e with pattern= FunApp (kind', spread state pre args)}
  | _ when has_tuple_arg -> unsupported "a library function taking a tuple"
  | _ ->
      let args' =
        eval_ordered ~hoist_item:(hoist_observable_expr state) pre args
          (fun local a -> rewrite state local a) in
      {e with pattern= FunApp (kind', args')}

and project_tree state pre tree = function
  | [] -> tree
  | k :: rest -> (
      match tree with
      | Node parts when k >= 1 && k <= List.length parts ->
          let indexed_parts = List.mapi (fun i p -> (i, p)) parts in
          let kept =
            eval_ordered ~hoist_item:(hoist_observable state) pre indexed_parts
              (fun local (i, p) ->
                if i = k - 1 then project_tree state local p rest
                else discard_observable state local p) in
          List.nth kept (k - 1)
      | _ -> unsupported "tuple projection")

(* Follow projection path [k1; k2; ...] through [inner], pushing through
   nested TupleProjection and Indexed nodes so split tuple variables like
   [n[i].2[j].1] project directly to [n.2.1[i, j]] without touching sibling
   leaves, while still evaluating and hoisting any observable sibling in
   tuple/array constructors. *)
and project_path state pre (inner : expr) path : expr tree =
  match path with
  | [] -> value_of state pre inner
  | k :: rest -> (
      match inner.pattern with
      | TupleProjection (inner', k') ->
          project_path state pre inner' (k' :: path)
      | Indexed (base, indices) ->
          let pre_base = ref [] in
          let projected = project_path state pre_base base path in
          let pre_idxs = ref [] in
          let indices = rewrite_indices state pre_idxs indices in
          let projected =
            if not (List.is_empty !pre_idxs) || index_list_has_effect indices
            then hoist_observable state pre_base projected
            else projected in
          append_pre pre !pre_base;
          let indices =
            if List.length (leaves projected) > 1 then
              List.map (hoist_observable_index state pre_idxs) indices
            else indices in
          append_pre pre !pre_idxs;
          let typed =
            zip_tree
              (nth_path (type_tree inner.meta.type_) path)
              (nth_path (ad_tree inner.meta.adlevel inner.meta.type_) path) in
          map_tree
            (fun (leaf, (type_, adlevel)) ->
              index_leaf leaf indices type_ adlevel)
            (zip_tree projected typed)
      | FunApp (CompilerInternal FnMakeTuple, parts)
        when k >= 1 && k <= List.length parts ->
          let indexed_parts = List.mapi (fun i part -> (i, part)) parts in
          let values =
            eval_ordered ~hoist_item:(hoist_observable state) pre indexed_parts
              (fun local (i, part) ->
                if i = k - 1 then project_path state local part rest
                else discard_observable state local (value_of state local part))
          in
          List.nth values (k - 1)
      | _ -> project_tree state pre (value_of state pre inner) path)

(* Component k of a tuple expression. *)
and project state pre (inner : expr) k : expr tree =
  project_path state pre inner [k]

(* The leaves of an expression, which may be of tuple type. *)
and value_of state pre (e : expr) : expr tree =
  if not (is_tuple_expr e) then Leaf (rewrite state pre e)
  else
    let meta = e.meta in
    match e.pattern with
    | Var name -> (
        match lookup state name with
        | Some tree -> tree
        | None -> unsupported ("tuple variable " ^ name))
    | TupleProjection (inner, k) -> project state pre inner k
    | Indexed (base, indices) ->
        let pre_base = ref [] in
        let tree = value_of state pre_base base in
        let pre_idxs = ref [] in
        let indices = rewrite_indices state pre_idxs indices in
        let tree =
          if not (List.is_empty !pre_idxs) || index_list_has_effect indices then
            hoist_observable state pre_base tree
          else tree in
        append_pre pre !pre_base;
        let indices =
          if List.length (leaves tree) > 1 then
            List.map (hoist_observable_index state pre_idxs) indices
          else indices in
        append_pre pre !pre_idxs;
        let typed = zip_tree (type_tree meta.type_) (ad_tree meta.adlevel meta.type_) in
        map_tree
          (fun (leaf, (type_, adlevel)) -> index_leaf leaf indices type_ adlevel)
          (zip_tree tree typed)
    | FunApp (CompilerInternal FnMakeTuple, parts) ->
        Node
          (eval_ordered ~hoist_item:(hoist_observable state) pre parts
             (fun local part -> value_of state local part))
    | FunApp (CompilerInternal FnMakeArray, elements) ->
        let types = type_tree meta.type_ in
        let ads = ad_tree meta.adlevel meta.type_ in
        let typed = leaves (zip_tree types ads) in
        (* Transposing row-major elements into column-major leaf arrays would
           reorder observable effects across rows; hoist observable leaves in
           row-major order first. Also hoist earlier elements whenever a later
           element emits into its local [pre]. *)
        let hoist_all =
          List.length elements > 1 && List.length typed > 1
          && List.exists has_observable_effect elements in
        let values =
          eval_ordered ~hoist_all ~hoist_item:(hoist_observable state) pre
            elements (fun local el -> value_of state local el)
          |> List.map leaves in
        let columns =
          List.mapi
            (fun k (type_, adlevel) ->
              let column =
                List.map
                  (fun row ->
                    match List.nth_opt row k with
                    | Some x -> x
                    | None -> unsupported "array of different tuples")
                  values in
              mk (FunApp (CompilerInternal FnMakeArray, column)) type_ adlevel meta.loc)
            typed in
        refill types columns
    | FunApp ((UserDefined _ | StanLib _), _) -> bind_call state pre e
    | TernaryIf (cond, a, b) ->
        let cond' = rewrite state pre cond in
        let result = temporary_tree state pre e in
        let arm v =
          let p = ref [] in
          let value = value_of state p v in
          let stores = assign_leaves meta.loc result value in
          stmt meta.loc (Block (List.rev !p @ stores)) in
        let arm_a = arm a in
        let arm_b = arm b in
        emit pre (stmt meta.loc (IfElse (cond', arm_a, Some arm_b)));
        result
    | Promotion (inner, ut, ad) ->
        (* A tuple promotion promotes each leaf to its component's type. *)
        let tree = value_of state pre inner in
        let targets = zip_tree (type_tree meta.type_) (ad_tree meta.adlevel meta.type_) in
        let scalars = zip_tree (type_tree ut) (ad_tree ad ut) in
        let typed = zip_tree targets scalars in
        map_tree
          (fun ((leaf : expr), ((type_, adlevel), (scalar, scalar_ad))) ->
            mk (Promotion (leaf, scalar, scalar_ad)) type_ adlevel leaf.meta.loc)
          (zip_tree tree typed)
    | _ -> unsupported "this kind of tuple expression"

(* A call returning a tuple that is not inlined: evaluated once into a
   temporary of the flat leaf tuple, then read through its projections (or a
   regular single-value temporary when the tuple has only one leaf). *)
and bind_call state pre (e : expr) =
  let meta = e.meta in
  let call =
    match e.pattern with
    | FunApp (kind, args) -> (
        match kind with
        | UserDefined _ -> Expr.Pattern.FunApp (kind, spread state pre args)
        | StanLib _ when higher_order args -> FunApp (kind, spread state pre args)
        | _ when List.exists is_tuple_expr args ->
            unsupported "a library function taking a tuple"
        | _ ->
            FunApp
              ( kind
              , eval_ordered ~hoist_item:(hoist_observable_expr state) pre args
                  (fun local a -> rewrite state local a) ))
    | _ -> unsupported "tuple call" in
  let ft = flat_type meta.type_ and fad = flat_ad meta.adlevel meta.type_ in
  let name = fresh state in
  declare state pre meta.loc name fad ft;
  emit pre (assign meta.loc name [] ft (mk call ft fad meta.loc));
  let tmp = variable name ft fad meta.loc in
  let typed = zip_tree (type_tree meta.type_) (ad_tree meta.adlevel meta.type_) in
  if not (is_tuple ft) then refill typed [tmp]
  else
    let k = ref 0 in
    map_tree
      (fun (type_, adlevel) ->
        incr k;
        mk (TupleProjection (tmp, !k)) type_ adlevel meta.loc)
      typed

(* Fresh unsized temporaries for a tuple value of e's type. *)
and temporary_tree state pre (e : expr) =
  let typed = zip_tree (type_tree e.meta.type_) (ad_tree e.meta.adlevel e.meta.type_) in
  map_tree
    (fun (type_, adlevel) ->
      let name = fresh state in
      declare state pre e.meta.loc name adlevel type_;
      variable name type_ adlevel e.meta.loc)
    typed

(* `target = value` leaf by leaf, each target a leaf variable, possibly
   indexed. *)
and assign_leaves loc target value =
  List.map
    (fun ((t : expr), v) -> store loc t v)
    (leaves (zip_tree target value))

and store loc (target : expr) value =
  match target.pattern with
  | Var name -> assign loc name [] target.meta.type_ value
  | Indexed ({pattern= Var name; meta}, indices) -> assign loc name indices meta.type_ value
  | _ -> unsupported "assigning through nested indexing of a tuple"

(* ---- statements -------------------------------------------------------- *)

let is_decl (s : stmt) = match s.pattern with Decl _ -> true | _ -> false

let decl_mentions_temporary state (s : stmt) =
  match s.pattern with
  | Decl {decl_type= Sized st; _} ->
      SizedType.fold
        (fun found e ->
          found
          || exists_expr
               (fun e ->
                 match e.pattern with
                 | Var name -> Hashtbl.mem state.temporaries name
                 | _ -> false)
               e)
        false st
  | _ -> false

let reads_param (s : stmt) =
  match s.pattern with
  | Decl {initialize= Assign {pattern= FunApp (CompilerInternal (FnReadParam _), _); _}; _}
    ->
      true
  | _ -> false

(* A statement after the statements its expressions need. When those declare
   temporaries, they and the statement go in a block of their own so a
   temporary never becomes transformed data or outlives its use; a variable
   the statement declares stays outside the block. *)
let finish state loc (pre : stmt list) (main : stmt list) =
  if not (List.exists is_decl pre) then pre @ main
  else if not (List.exists is_decl main) then [stmt loc (Block (pre @ main))]
  else if List.exists (fun s -> decl_mentions_temporary state s || reads_param s) main then
    pre @ main
  else
    let outside, inside =
      List.fold_left
        (fun (outside, inside) (s : stmt) ->
          match s.pattern with
          | Decl ({decl_id; decl_type; initialize= Assign init; _} as d) ->
              ( {s with pattern= Decl {d with initialize= Uninit}} :: outside
              , assign s.meta decl_id [] (Type.to_unsized decl_type) init :: inside )
          | Decl _ -> (s :: outside, inside)
          | _ -> (outside, s :: inside))
        ([], []) main in
    List.rev outside @ [stmt loc (Block (pre @ List.rev inside))]

let with_pre state loc f =
  let pre = ref [] in
  let main = f pre in
  finish state loc (List.rev !pre) main

let block_of loc = function
  | [s] -> s
  | stmts -> stmt loc (Block stmts)

let rewrite_sized state pre (st : expr SizedType.t) =
  SizedType.map (rewrite state pre) st

let rewrite_type state pre = function
  | Type.Sized st -> Type.Sized (rewrite_sized state pre st)
  | Unsized t -> Unsized t

(* The tree of lvalue leaves an assignment's left side names. *)
let rec target_of state pre (lbase, indices) : expr tree =
  let tree =
    match lbase with
    | Stmt.Pattern.LVariable name -> (
        match lookup state name with
        | Some tree -> tree
        | None -> unsupported ("tuple variable " ^ name))
    | LTupleProjection (inner, k) -> (
        match target_of state pre inner with
        | Node parts when k >= 1 && k <= List.length parts -> List.nth parts (k - 1)
        | _ -> unsupported "tuple projection") in
  if List.is_empty indices then tree
  else
    let indices = rewrite_indices state pre indices in
    let indices =
      if List.length (leaves tree) > 1 then
        let names = List.filter_map (fun (l : expr) ->
          match l.pattern with Var n | Indexed ({pattern= Var n; _}, _) -> Some n | _ -> None)
          (leaves tree) in
        List.map
          (map_index_ltr (fun i ->
               if mentions names i then copy state pre i
               else if has_observable_effect i then hoist state pre i
               else i))
          indices
      else indices in
    map_tree
      (fun (leaf : expr) ->
        (match leaf.pattern with
        | Indexed (_, first) when not (all_single first) ->
            unsupported "indexing after a multiple index of a tuple"
        | _ -> ());
        (* The type is that of the leaf variable, which is what stores need. *)
        index_leaf leaf indices leaf.meta.type_ leaf.meta.adlevel)
      tree

let rec lvalue_root (lbase, _) =
  match lbase with
  | Stmt.Pattern.LVariable name -> name
  | LTupleProjection (inner, _) -> lvalue_root inner

let is_projection_lvalue (lbase, _) =
  match lbase with Stmt.Pattern.LTupleProjection _ -> true | LVariable _ -> false

let leaf_name (leaf : expr) =
  match leaf.pattern with
  | Var n | Indexed ({pattern= Var n; _}, _) -> n
  | _ -> ""

let rewrite_assignment state loc pre lvalue ut rhs =
  let root = lvalue_root lvalue in
  match lookup state root with
  | None ->
      if is_projection_lvalue lvalue then unsupported ("tuple variable " ^ root);
      let lbase, indices = lvalue in
      let pre_rhs = ref [] in
      let rhs = rewrite state pre_rhs rhs in
      let pre_lhs = ref [] in
      let indices = rewrite_indices state pre_lhs indices in
      let rhs =
        if not (List.is_empty !pre_lhs) then
          hoist_observable_expr state pre_rhs rhs
        else rhs in
      append_pre pre !pre_rhs;
      append_pre pre !pre_lhs;
      [stmt loc (Assignment ((lbase, indices), ut, rhs))]
  | Some _ -> (
      let pre_rhs = ref [] in
      let value = value_of state pre_rhs rhs in
      let pre_lhs = ref [] in
      let target = target_of state pre_lhs lvalue in
      let value =
        if not (List.is_empty !pre_lhs) then
          hoist_observable state pre_rhs value
        else value in
      append_pre pre !pre_rhs;
      append_pre pre !pre_lhs;
      let targets = leaves target and values = leaves value in
      if List.length targets <> List.length values then
        unsupported "tuple assignment of different shapes";
      (* A leaf read after an earlier leaf was written is copied first. *)
      let written = List.map leaf_name targets in
      let aliased =
        List.exists
          (fun (k, v) -> mentions (List.filteri (fun j _ -> j < k) written) v)
          (List.mapi (fun k v -> (k, v)) values) in
      let value =
        if List.length targets > 1 && aliased then
          map_tree (fun (v : expr) ->
              match v.pattern with Lit _ -> v | _ -> copy state pre v) value
        else value in
      match (target, value) with
      | Leaf t, Leaf v -> [store loc t v]
      | _ -> assign_leaves loc target value)

(* print and reject spell a tuple as stan_print does: (a,b). An array of
   tuples is passed whole, as the tuple of its leaf arrays. *)
let rec spell loc (t : UnsizedType.t) adlevel value =
  let text s = mk (Lit (Str, s)) UReal DataOnly loc in
  match (t, value) with
  | _, Leaf v -> [v]
  | UTuple parts, Node values when List.length parts = List.length values ->
      let ads =
        match adlevel with
        | UnsizedType.TupleAD l when List.length l = List.length parts -> l
        | a -> List.map (fun _ -> a) parts in
      let inner =
        List.mapi
          (fun k ((part, ad), v) ->
            (if k > 0 then [text ","] else []) @ spell loc part ad v)
          (List.combine (List.combine parts ads) values) in
      (text "(" :: List.concat inner) @ [text ")"]
  | UArray _, _ -> [array_of_tuples loc t adlevel value]
  | _ -> unsupported "printing a tuple"

(* An array of tuples as the tuple of its components' leaf arrays, a nested
   tuple component nesting, each typed as the component under the array's
   dimensions. *)
and array_of_tuples loc (t : UnsizedType.t) adlevel value =
  let rec strip depth = function
    | UnsizedType.UArray inner -> strip (depth + 1) inner
    | inner -> (depth, inner) in
  match (strip 0 t, value) with
  | _, Leaf v -> v
  | (depth, UTuple parts), Node values when List.length parts = List.length values ->
      let ads =
        match adlevel with
        | UnsizedType.TupleAD l when List.length l = List.length parts -> l
        | a -> List.map (fun _ -> a) parts in
      make_tuple
        (List.map2
           (fun (part, ad) v -> array_of_tuples loc (wrap_array depth part) ad v)
           (List.combine parts ads) values)
        t adlevel loc
  | _ -> unsupported "printing a tuple"

let read_constrain_dims constrain st =
  let rec constrain_get_dims (st : expr SizedType.t) =
    match st with
    | SInt | SReal | SComplex | STuple _ -> []
    | SArray (t, dim) -> dim :: constrain_get_dims t
    | SVector (_, d) | SRowVector (_, d) | SComplexVector d | SComplexRowVector d -> [d]
    | SMatrix (_, _, dim2) | SComplexMatrix (_, dim2) -> [dim2] in
  match constrain with
  | Transformation.CholeskyCorr | Correlation | Covariance -> constrain_get_dims st
  | _ -> SizedType.get_dims st

(* stanc3 reads a tuple parameter one component at a time, an array of
   tuples in loops over its elements. The reads of `name` among stmts, as
   (component path, read) pairs, or None if stmts do anything else. *)
let rec param_reads name (s : stmt) =
  match s.pattern with
  | Assignment (lvalue, _, {pattern= FunApp (CompilerInternal (FnReadParam {constrain; _}), []); meta})
    when String.equal (lvalue_root lvalue) name ->
      let rec path (lbase, _) acc =
        match lbase with
        | Stmt.Pattern.LVariable _ -> acc
        | LTupleProjection (inner, k) -> path inner (k :: acc) in
      Some [(path lvalue [], (constrain, meta))]
  | For {body; _} -> param_reads name body
  | Block body | SList body ->
      List.fold_left
        (fun acc s ->
          match (acc, param_reads name s) with
          | Some a, Some b -> Some (a @ b)
          | _ -> None)
        (Some []) body
  | _ -> None

type proc = {tuple_params: string list}

(* The split tuple variables a statement names: those it reads, assigns or
   loops over that are bound to leaves in this scope. *)
let split_names state (s : stmt) =
  let found = ref [] in
  let note name =
    match lookup state name with
    | Some _ when not (List.mem name !found) -> found := name :: !found
    | _ -> () in
  let rec expr (e : expr) =
    (match e.pattern with Var name -> note name | _ -> ());
    Expr.Pattern.fold (fun () e -> expr e) () e.pattern in
  let rec stmt (s : stmt) =
    (match s.pattern with
    | Assignment (lvalue, _, _) -> note (lvalue_root lvalue)
    | _ -> ());
    Stmt.Pattern.fold (fun () e -> expr e) (fun () s -> stmt s) () s.pattern in
  stmt s;
  List.rev !found

(* A statement the pass cannot rewrite is left as it was, for the runtime to
   refuse, unless it names a tuple already split into leaves: the whole
   variable no longer exists, so that is a compile error. *)
let rec rewrite_stmt state proc (s : stmt) : stmt list =
  try rewrite_stmt_exn state proc s
  with Unsupported what ->
    (match s.pattern with
    | Decl {decl_id; _} -> bind state decl_id None
    | _ -> ());
    (match split_names state s with
    | [] -> ()
    | names ->
        raise
          (Portable_mir.Not_supported
             ( "stanli does not support " ^ what ^ " ("
             ^ String.concat ", " names ^ ") yet" )));
    [s]

and rewrite_body state proc (s : stmt) : stmt =
  scoped state (fun () ->
      match s.pattern with
      | Block body -> {s with pattern= Block (rewrite_block state proc body)}
      | _ -> block_of s.meta (rewrite_stmt state proc s))

and rewrite_block state proc (stmts : stmt list) : stmt list =
  match stmts with
  | [] -> []
  | ({pattern= Decl {decl_id; decl_type= Sized st; decl_adtype; decl_annotations; _}; meta}
     as s)
    :: rest
    when List.mem decl_id proc.tuple_params -> (
      let rec take acc = function
        | s :: rest -> (
            match param_reads decl_id s with
            | Some reads when not (List.is_empty reads) -> take (acc @ reads) rest
            | _ -> (acc, s :: rest))
        | [] -> (acc, []) in
      let reads, rest' = take [] rest in
      match
        try
          Some
            (with_pre state meta (fun pre ->
                 let st = rewrite_sized state pre st in
                 let t = SizedType.to_unsized st in
                 let named = bind_tuple state decl_id t decl_adtype meta in
                 let paths = leaves (path_tree t) in
                 let sized = leaves (sized_tree st) in
                 if
                   List.length paths <> List.length named
                   || List.length sized <> List.length named
                 then unsupported "tuple parameter of different shapes";
                 List.map2
                   (fun (path, (name, _, adlevel)) leaf_st ->
                     let read_constrain, (read_meta : Expr.Typed.Meta.t) =
                       match List.assoc_opt path reads with
                       | Some r -> r
                       | None -> unsupported "a parameter component without a read" in
                     let constrain =
                       Transformation.map (rewrite state pre) read_constrain in
                     let init =
                       mk
                         (FunApp
                            ( CompilerInternal
                                (FnReadParam
                                   { constrain
                                   ; dims= read_constrain_dims constrain leaf_st
                                   ; mem_pattern= SizedType.get_mem_pattern leaf_st })
                            , [] ))
                         (SizedType.to_unsized leaf_st) (scalar_ad read_meta.adlevel)
                         read_meta.loc in
                     stmt meta
                       (Decl
                          { decl_adtype= adlevel
                          ; decl_id= name
                          ; decl_type= Sized leaf_st
                          ; initialize= Assign init
                          ; decl_annotations }))
                   (List.combine paths named) sized))
        with Unsupported _ -> None
      with
      | Some stmts -> stmts @ rewrite_block state proc rest'
      | None ->
          bind state decl_id None;
          s :: rewrite_block state proc rest)
  | s :: rest ->
      let first = rewrite_stmt state proc s in
      first @ rewrite_block state proc rest

and rewrite_stmt_exn state proc (s : stmt) : stmt list =
  let loc = s.meta in
  let same pattern = [{s with pattern}] in
  match s.pattern with
  | Decl ({decl_id; decl_type; decl_adtype; initialize; decl_annotations} as d) ->
      let t = Type.to_unsized decl_type in
      if not (is_tuple t) then
        with_pre state loc (fun pre ->
            let decl_type = rewrite_type state pre decl_type in
            let initialize =
              match initialize with
              | Assign e -> Stmt.Pattern.Assign (rewrite state pre e)
              | i -> i in
            bind state decl_id None;
            [{s with pattern= Decl {d with decl_type; initialize}}])
      else
        with_pre state loc (fun pre ->
            let value =
              match initialize with
              | Assign e -> Some (value_of state pre e)
              | _ -> None in
            let types =
              match rewrite_type state pre decl_type with
              | Sized st -> map_tree (fun st -> Type.Sized st) (sized_tree st)
              | Unsized t -> map_tree (fun t -> Type.Unsized t) (type_tree t) in
            let named = bind_tuple state decl_id t decl_adtype loc in
            let type_leaves = leaves types in
            let inits =
              match value with
              | Some v -> List.map (fun v -> Stmt.Pattern.Assign v) (leaves v)
              | None -> List.map (fun _ -> initialize) named in
            if
              List.length inits <> List.length named
              || List.length type_leaves <> List.length named
            then unsupported "tuple declaration of different shapes";
            List.map2
              (fun ((name, _, adlevel), decl_type) initialize ->
                stmt loc
                  (Decl
                     { decl_adtype= adlevel
                     ; decl_id= name
                     ; decl_type
                     ; initialize
                     ; decl_annotations }))
              (List.combine named type_leaves)
              inits)
  | Assignment (lvalue, ut, rhs) ->
      with_pre state loc (fun pre -> rewrite_assignment state loc pre lvalue ut rhs)
  | TargetPE e -> with_pre state loc (fun pre -> same (TargetPE (rewrite state pre e)))
  | JacobianPE e -> with_pre state loc (fun pre -> same (JacobianPE (rewrite state pre e)))
  | NRFunApp (kind, args) ->
      with_pre state loc (fun pre -> rewrite_nr_call state loc pre kind args)
  | Return (Some e) when is_tuple_expr e ->
      with_pre state loc (fun pre ->
          let value = value_of state pre e in
          let t = e.meta.type_ in
          let returned =
            match leaves value with
            | [leaf] -> leaf
            | parts ->
                make_tuple parts (flat_type t) (flat_ad e.meta.adlevel t)
                  e.meta.loc in
          same (Return (Some returned)))
  | Return (Some e) ->
      with_pre state loc (fun pre -> same (Return (Some (rewrite state pre e))))
  | Return None | Break | Continue | Skip -> [s]
  | IfElse (cond, a, b) ->
      with_pre state loc (fun pre ->
          let cond = rewrite state pre cond in
          let a = rewrite_body state proc a in
          let b = Option.map (rewrite_body state proc) b in
          same (IfElse (cond, a, b)))
  | While (cond, body) ->
      let pre = ref [] in
      let cond' = rewrite state pre cond in
      let body' = rewrite_body state proc body in
      if List.is_empty !pre then same (While (cond', body'))
      else
        (* The condition's statements run at the top of each iteration, so
           `continue` reaches them too. *)
        let check = stmt loc (IfElse (cond', stmt loc Skip, Some (stmt loc Break))) in
        same
          (While
             (one, stmt loc (Block (List.rev !pre @ [check; body']))))
  | For {loopvar; lower; upper; body} ->
      let pre_lower = ref [] in
      let lower' = rewrite state pre_lower lower in
      let pre_upper = ref [] in
      let upper' = rewrite state pre_upper upper in
      let body' =
        scoped state (fun () ->
            bind state loopvar None;
            rewrite_body state proc body) in
      if List.is_empty !pre_upper then
        let loop = stmt loc (For {loopvar; lower= lower'; upper= upper'; body= body'}) in
        if List.is_empty !pre_lower then [loop]
        else [stmt loc (Block (List.rev !pre_lower @ [loop]))]
      else
        (* Re-evaluate [upper] on every iteration, matching Stan's [for]
           semantics while keeping [lower] evaluated once at loop entry and
           preserving [continue]/[break] behavior. *)
        let ctr = fresh state in
        declare state pre_lower loc ctr DataOnly UInt;
        emit pre_lower (assign loc ctr [] UInt lower');
        let ctr_var = variable ctr UInt DataOnly loc in
        let done_cond =
          mk (FunApp (Operator Greater, [ctr_var; upper'])) UInt DataOnly loc in
        let check = stmt loc (IfElse (done_cond, stmt loc Break, None)) in
        let decl_lv =
          stmt loc
            (Decl
               { decl_adtype= DataOnly
               ; decl_id= loopvar
               ; decl_type= Unsized UInt
               ; initialize= Uninit
               ; decl_annotations= [] }) in
        let init_lv = assign loc loopvar [] UInt ctr_var in
        let step_ctr =
          assign loc ctr [] UInt
            (mk (FunApp (Operator Plus, [ctr_var; one])) UInt DataOnly loc) in
        let iter_body = stmt loc (Block [decl_lv; init_lv; step_ctr; body']) in
        let loop =
          stmt loc
            (While
               (one, stmt loc (Block (List.rev !pre_upper @ [check; iter_body])))) in
        [stmt loc (Block (List.rev !pre_lower @ [loop]))]
  | Block body ->
      scoped state (fun () -> same (Block (rewrite_block state proc body)))
  | Profile (name, body) ->
      scoped state (fun () -> same (Profile (name, rewrite_block state proc body)))
  | SList body -> same (SList (rewrite_block state proc body))

and rewrite_nr_call state loc pre (kind : expr Fun_kind.t) args =
  let call kind args = [stmt loc (NRFunApp (kind, args))] in
  match (kind, args) with
  | CompilerInternal FnReadData, [({pattern= Var name; _} as v); context; {pattern= Lit (Str, key); meta}]
    when is_tuple_expr v -> (
      (* CmdStan's JSON reader names a tuple's leaves by their slots. *)
      match lookup state name with
      | None -> unsupported ("tuple variable " ^ name)
      | Some tree ->
          let tree_leaves = leaves tree in
          let path_leaves = leaves (path_tree v.meta.type_) in
          if List.length tree_leaves <> List.length path_leaves then
            unsupported "tuple read of different shapes";
          List.map2
            (fun (leaf : expr) path ->
              stmt loc
                (NRFunApp
                   ( kind
                   , [ leaf; context
                     ; { pattern= Lit (Str, Portable_mir.tuple_leaf_name key path)
                       ; meta= {meta with type_= leaf.meta.type_; adlevel= DataOnly} } ] )))
            tree_leaves path_leaves)
  | CompilerInternal (FnPrint | FnReject | FnFatalError), _ ->
      let args =
        eval_ordered ~hoist_item:(hoist_observable state) pre args
          (fun local (a : expr) ->
            if is_tuple_expr a then value_of state local a
            else Leaf (rewrite state local a))
        |> List.map2
             (fun (a : expr) v ->
               if is_tuple_expr a then
                 spell a.meta.loc a.meta.type_ a.meta.adlevel v
               else leaves v)
             args
        |> List.concat in
      call kind args
  | CompilerInternal (FnCheck {var; _}), _ when is_tuple_expr var ->
      unsupported "checking a whole tuple"
  | CompilerInternal (FnWriteParam {var; _}), _ when is_tuple_expr var ->
      unsupported "writing a whole tuple"
  | CompilerInternal _, _ when List.exists is_tuple_expr args ->
      unsupported "a compiler function taking a tuple"
  | CompilerInternal (FnCheck {trans; var_name; var}), _ ->
      rewrite_check state loc pre trans var_name var args
  | CompilerInternal internal, _ ->
      let internal = Internal_fun.map (rewrite state pre) internal in
      call (CompilerInternal internal)
        (eval_ordered ~hoist_item:(hoist_observable_expr state) pre args
           (fun local a -> rewrite state local a))
  | UserDefined _, _ -> call kind (spread state pre args)
  | StanLib _, _ when higher_order args -> call kind (spread state pre args)
  | _, _ when List.exists is_tuple_expr args ->
      unsupported "a library function taking a tuple"
  | _, _ ->
      call kind
        (eval_ordered ~hoist_item:(hoist_observable_expr state) pre args
           (fun local a -> rewrite state local a))

(* stanc3 writes each bound of a check twice: in [trans], and in [args] as
   the bound itself or, for an element of an array, the bound indexed like the
   element. The bounds are rewritten once, so a bound that calls a function
   runs once, and each argument is rebuilt from the bound it copies. *)
and rewrite_check state loc pre trans var_name var args =
  let bounds = Transformation.fold (fun acc b -> b :: acc) [] trans |> List.rev in
  let rewritten =
    eval_ordered ~hoist_item:(hoist_observable_expr state) pre bounds
      (fun local b -> rewrite state local b) in
  let pairs = List.combine bounds rewritten in
  let from_bound (arg : expr) =
    match List.find_opt (fun (b, _) -> Expr.Typed.equal arg b) pairs with
    | Some (_, b') -> Some b'
    | None -> (
      match arg.pattern with
      | Indexed (base, indices)
        when not (index_list_has_effect indices) -> (
        match List.find_opt (fun (b, _) -> Expr.Typed.equal base b) pairs with
        | Some (_, b') -> Some {arg with pattern= Indexed (b', indices)}
        | None -> None )
      | Lit _ -> Some arg
      | _ -> None ) in
  let args =
    match List.map from_bound args with
    | derived when List.for_all Option.is_some derived ->
        List.map Option.get derived
    | _ ->
        eval_ordered ~hoist_item:(hoist_observable_expr state) pre args
          (fun local a -> rewrite state local a) in
  (* [map] may visit a pair's components in either order, so each bound is
     looked up by identity rather than by position. *)
  let trans = Transformation.map (fun b -> List.assq b pairs) trans in
  let var = rewrite state pre var in
  [ stmt loc
      (NRFunApp (CompilerInternal (FnCheck {trans; var_name; var}), args)) ]

let rewrite_fundef state (fd : stmt Program.fun_def) =
  scoped state (fun () ->
      let fdargs =
        List.concat_map
          (fun (ad, name, t) ->
            if is_tuple t then
              List.map (fun (n, ty, a) -> (a, n, ty))
                (bind_tuple state name t ad fd.fdloc)
            else (
              bind state name None;
              [(ad, name, flat_fun_type t)]))
          fd.fdargs in
      let fdrt =
        match fd.fdrt with
        | ReturnType t when is_tuple t -> UnsizedType.ReturnType (flat_type t)
        | rt -> rt in
      let proc = {tuple_params= []} in
      let fdbody =
        Option.map
          (fun (body : stmt) -> block_of body.meta (rewrite_stmt state proc body))
          fd.fdbody in
      {fd with fdargs; fdrt; fdbody})

exception Found_tuple

(* Raises Found_tuple at the first tuple type a statement declares or an
   expression in it has, so a program without tuples is walked once and
   allocates nothing. *)
let rec find_tuple_expr (e : expr) =
  if is_tuple e.meta.type_ then raise Found_tuple;
  Expr.Pattern.fold (fun () e -> find_tuple_expr e) () e.pattern

(* Statements are searched from a worklist rather than by recursion, since an
   else-if chain nests one statement per branch. The search only raises, so
   the order in which it visits statements does not matter. *)
let find_tuple_stmt (s : stmt) =
  let rec search = function
    | [] -> ()
    | (s : stmt) :: rest ->
        (match s.pattern with
        | Decl {decl_type; _} when is_tuple (Type.to_unsized decl_type) ->
            raise Found_tuple
        | _ -> ());
        search
          (Stmt.Pattern.fold
             (fun pending e ->
               find_tuple_expr e;
               pending)
             (fun pending s -> s :: pending)
             rest s.pattern) in
  search [s]

(* reverse_mode_log_prob is stanc3's second copy of log_prob, so it holds a
   tuple exactly when log_prob does. *)
let has_tuples (mir : Program.Typed.t) =
  try
    List.iter
      (fun (fd : stmt Program.fun_def) ->
        if
          List.exists (fun (_, _, t) -> is_tuple t) fd.fdargs
          || match fd.fdrt with ReturnType t -> is_tuple t | Void -> false
        then raise Found_tuple;
        Option.iter find_tuple_stmt fd.fdbody)
      mir.functions_block;
    List.iter (List.iter find_tuple_stmt)
      [ mir.prepare_data; mir.log_prob; mir.generate_quantities
      ; mir.transform_inits; mir.unconstrain_array ];
    false
  with Found_tuple -> true

let scalarize (mir : Program.Typed.t) : Program.Typed.t =
  if not (has_tuples mir) then mir
  else
    let tuple_params =
      List.filter_map
        (fun (name, _, (o : _ Program.outvar)) ->
          match o.out_block with
          | Parameters when SizedType.contains_tuple o.out_constrained_st -> Some name
          | _ -> None)
        mir.output_vars in
    let plain = {tuple_params= []} in
    let reading = {tuple_params} in
    let functions_block =
      List.map (fun fd -> rewrite_fundef (make_state ()) fd) mir.functions_block
    in
    let data_state = make_state () in
    scoped data_state (fun () ->
        let prepare_data = rewrite_block data_state plain mir.prepare_data in
        let section proc stmts =
          let proc_state =
            make_state ~counter:data_state.counter
              ~temporaries:(Hashtbl.copy data_state.temporaries)
              ~scopes:data_state.scopes () in
          scoped proc_state (fun () -> rewrite_block proc_state proc stmts) in
        let log_prob = section reading mir.log_prob in
        let reverse_mode_log_prob = section reading mir.reverse_mode_log_prob in
        let generate_quantities = section reading mir.generate_quantities in
        let transform_inits = section plain mir.transform_inits in
        let unconstrain_array = section plain mir.unconstrain_array in
        { mir with
          functions_block
        ; prepare_data
        ; log_prob
        ; reverse_mode_log_prob
        ; generate_quantities
        ; transform_inits
        ; unconstrain_array })
