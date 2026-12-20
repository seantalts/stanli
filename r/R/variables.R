# Unified variable-schema, column selection, and array/tuple unflattening.
#
# Runtime variable lists map each runtime name (`mu`, `tp:1`, `g.1:2`) to its
# integer dimension vector (integer(0) for scalars, first index fastest).
# Column names follow Stan's order with cmdstanr's tuple repair (`g[1:2,3]`).

# Canonical base identifier for either column names (`beta[1]`, `g[1:2,3]`,
# `tp:1`, `mu`) or runtime variable names (`g.1:2`, `tp:1`, `mu`).
column_base <- function(columns) {
  sub("[\\[.:].*$", "", columns, perl = TRUE)
}

# The runtime gives each slot of a tuple as a variable (`tp:2`, `g.1:1`);
# the variable a user names is the base before the first `.`, `:`, or `[`.
variable_base <- column_base

# Column names in Stan's order, `theta[1,2]` for an element. Tuple columns
# follow cmdstanr's repair of the CmdStan CSV name: `g.1:2.3` is `g[1:2,3]`.
variable_columns <- function(variables) {
  if (!length(variables)) return(character(0))
  csv <- unlist(lapply(names(variables), function(name) {
    dims <- variables[[name]]
    if (!length(dims)) return(name)
    if (prod(dims) == 0) return(character(0))
    index <- as.matrix(expand.grid(lapply(dims, seq_len)))
    paste0(name, ".", apply(index, 1L, paste, collapse = "."))
  }), use.names = FALSE)
  if (!length(csv)) return(character(0))
  indexed <- grepl(".", csv, fixed = TRUE)
  csv[indexed] <- paste0(gsub(".", ",", sub(".", "[", csv[indexed], fixed = TRUE),
                              fixed = TRUE), "]")
  csv
}

# The runtime variable each column belongs to.
column_variables <- function(variables) {
  if (!length(variables)) return(character(0))
  rep(names(variables), vapply(variables, function(d) as.integer(prod(d)),
                               integer(1)))
}

# The steps from a tuple's base to one slot: "2" for a slot, "[1,2]" for an
# array index. `g.1:2.3` is "[1]", "2", "[3]".
tuple_steps <- function(name) {
  parts <- strsplit(name, ":", fixed = TRUE)[[1L]]
  index <- function(i) if (length(i)) paste0("[", paste(i, collapse = ","), "]")
  head <- strsplit(parts[1L], ".", fixed = TRUE)[[1L]]
  steps <- index(head[-1L])
  for (part in parts[-1L]) {
    p <- strsplit(part, ".", fixed = TRUE)[[1L]]
    steps <- c(steps, p[1L], index(p[-1L]))
  }
  steps
}

# The declared variables with each tuple under its base name: an array of
# tuples has its array dims, a plain tuple none.
variable_groups <- function(variables) {
  if (!length(variables)) return(stats::setNames(list(), character(0)))
  bases <- variable_base(names(variables))
  unique_bases <- unique(bases)
  groups <- lapply(unique_bases, function(base) {
    slots <- names(variables)[bases == base]
    if (identical(slots, base)) return(variables[[base]])
    first <- vapply(slots, function(s) tuple_steps(s)[1L], "")
    if (!startsWith(first[1L], "[")) return(integer(0))
    parse_bracket_indices(first)$dims
  })
  stats::setNames(groups, unique_bases)
}

# A tuple's slots as nested lists keyed "1", "2", ..., CmdStan's JSON shape.
# An array of tuples puts its dims after the leading dim of each slot's
# values, before the slot's own dims.
nest_tuple_slots <- function(slots) fold_tuple_slots(slots, stack_tuple_elements)

# A tuple's slots, named as the runtime names them (`g.2:1.3`), folded into
# one tree: a tuple is a list keyed "1", "2", ... in slot order, and an array
# of tuples is `combine_array(elements, dims)`, with the elements first index
# fastest whatever order the slots came in.
fold_tuple_slots <- function(slots, combine_array) {
  steps <- lapply(names(slots), tuple_steps)
  build <- function(entries, depth) {
    if (length(entries) == 1L && length(steps[[entries]]) < depth)
      return(slots[[entries]])
    keys <- vapply(entries, function(i) steps[[i]][depth], "")
    unique_keys <- unique(keys)
    child <- function(k) build(entries[keys == k], depth + 1L)
    if (!startsWith(unique_keys[1L], "[")) {
      unique_keys <- unique_keys[order(as.integer(unique_keys))]
      return(stats::setNames(lapply(unique_keys, child), unique_keys))
    }
    index <- parse_bracket_indices(unique_keys)
    combine_array(lapply(unique_keys[index$order], child), index$dims)
  }
  build(seq_along(slots), 1L)
}

stack_tuple_elements <- function(elements, dims) {
  if (is.list(elements[[1L]]))
    return(lapply(stats::setNames(nm = names(elements[[1L]])), function(slot)
      stack_tuple_elements(lapply(elements, `[[`, slot), dims)))
  shape <- dim(elements[[1L]])
  leaf <- shape[-1L]
  stacked <- array(unlist(elements, use.names = FALSE),
                   dim = c(shape[1L], leaf, dims))
  aperm(stacked, c(1L, length(leaf) + 1L + seq_along(dims), 1L + seq_along(leaf)))
}

# A tuple's slots, named as the runtime names them (`g.2:1.3`), as one
# value: a tuple is a list keyed "1", "2", .... With `natural`, an array of
# tuples is a list of tuples with a dim, the R form that the declarations
# turn into JSON; otherwise it is nested as reader_nest() says, ready for
# the JSON reader.
tuple_init_value <- function(slots, natural = FALSE) {
  fold_tuple_slots(slots, if (natural) function(elements, dims) {
    dim(elements) <- dims
    elements
  } else reader_nest)
}

# Build a cached variable schema once from a runtime variables list.
build_variable_schema <- function(variables) {
  columns <- as.character(variable_columns(variables))
  col_vars <- as.character(column_variables(variables))
  list(
    variables = variables,
    columns = columns,
    col_vars = col_vars,
    col_bases = column_base(col_vars),
    groups = variable_groups(variables)
  )
}

# Append one variable (typically `lp__`) to a cached schema without rebuilding.
append_schema_variable <- function(schema, name, dims = integer(0)) {
  new_cols <- if (!length(dims)) name else
    as.character(variable_columns(stats::setNames(list(dims), name)))
  new_base <- column_base(name)
  list(
    variables = c(schema$variables, stats::setNames(list(dims), name)),
    columns = c(schema$columns, new_cols),
    col_vars = c(schema$col_vars, rep(name, length(new_cols))),
    col_bases = c(schema$col_bases, rep(new_base, length(new_cols))),
    groups = c(schema$groups, stats::setNames(list(dims), new_base))
  )
}

# Cached schema for a model or fit's model, with fallback for legacy objects
# deserialized before schemas were stored.
model_variable_schema <- function(x) {
  model <- if (inherits(x, "stanli_model")) x else x$model
  if (!is.null(model$variable_schema)) return(model$variable_schema)
  if (!is.null(model$variables)) return(build_variable_schema(model$variables))
  build_variable_schema(stanfit_column_layout(x$columns)$dimensions)
}

# Cached schema for a fit, honoring a stored filtered schema when present.
fit_variable_schema <- function(x) {
  if (!is.null(x$variable_schema)) return(x$variable_schema)
  model_variable_schema(x)
}

# The variables of a model or of a fit's model. A model saved before models
# carried their variables has only its column names to go on.
model_variables <- function(x) {
  model <- if (inherits(x, "stanli_model")) x else x$model
  if (!is.null(model$variables)) return(model$variables)
  stanfit_column_layout(x$columns)$dimensions
}

variable_layout <- function(variables) {
  list(parameters = names(variables), dimensions = variables)
}

# How a fit's columns map to the model's variables: `col_vars` names the
# variable of each column, and `variables` keeps the variables that have
# columns. When a variable has only some of its columns, as after a filtered
# read of CSV output, `rebuild` makes the layout again from the column names
# themselves, and col_vars then follows that layout. Without `rebuild`,
# col_vars always names the model's variables (NA for a column the model does
# not have), as extract() and summary() need for element subsets.
fit_column_variables <- function(variables, columns, rebuild = TRUE,
                                 schema = NULL) {
  if (!is.null(schema)) {
    all_cols <- schema$columns
    all_col_vars <- schema$col_vars
    variables <- schema$variables
  } else {
    all_col_vars <- as.character(column_variables(variables))
    all_cols <- as.character(variable_columns(variables))
  }
  if (identical(columns, all_cols))
    return(list(variables = variables, col_vars = all_col_vars))
  col_vars <- all_col_vars[match(columns, all_cols)]
  present <- unique(col_vars[!is.na(col_vars)])
  whole <- !anyNA(col_vars) && all(vapply(present, function(v)
    identical(columns[col_vars == v], all_cols[all_col_vars == v]),
    logical(1)))
  if (whole || !rebuild)
    return(list(variables = variables[present], col_vars = col_vars))
  rebuilt <- stanfit_column_layout(columns)$dimensions
  list(variables = rebuilt,
       col_vars = as.character(column_variables(rebuilt)))
}

# Canonical column selection primitive.
# - mode = "base": matches `column_base(columns)` strictly against `names`.
# - mode = "element_or_base": matches exact column names, base names, or
#   indexed/tuple-slot prefixes (`name[`, `name:`).
# - preserve_order = TRUE preserves the order of `names` (deduplicated).
# - missing_fn, if supplied, is called with missing names (one per element when
#   preserve_order = TRUE, or the full missing vector otherwise).
select_column_indices <- function(columns, names,
                                  mode = c("base", "element_or_base"),
                                  include = TRUE,
                                  preserve_order = FALSE,
                                  col_bases = NULL,
                                  missing_fn = NULL) {
  mode <- match.arg(mode)
  if (is.null(names))
    return(if (include) seq_along(columns) else integer(0))
  if (!length(names))
    return(if (include) integer(0) else seq_along(columns))
  bases <- if (is.null(col_bases)) column_base(columns) else col_bases
  if (mode == "base") {
    if (!is.null(missing_fn)) {
      missing <- names[!(names %in% bases)]
      if (length(missing)) missing_fn(missing)
    }
    if (preserve_order) {
      idx <- unique(unlist(lapply(names, function(n) which(bases == n)),
                           use.names = FALSE))
      return(if (include) idx else setdiff(seq_along(columns), idx))
    }
    matched <- bases %in% names
    return(which(if (include) matched else !matched))
  }
  if (preserve_order) {
    hits <- lapply(names, function(n) {
      idx <- which(columns == n | bases == n |
                     startsWith(columns, paste0(n, "[")) |
                     startsWith(columns, paste0(n, ":")))
      if (!length(idx) && !is.null(missing_fn)) missing_fn(n)
      idx
    })
    idx <- unique(unlist(hits, use.names = FALSE))
    return(if (include) idx else setdiff(seq_along(columns), idx))
  }
  matched <- columns %in% names | bases %in% names
  remaining <- names[!(names %in% columns | names %in% bases)]
  missing <- character(0)
  if (length(remaining)) {
    for (n in remaining) {
      idx <- which(startsWith(columns, paste0(n, "[")) |
                     startsWith(columns, paste0(n, ":")))
      if (length(idx)) matched[idx] <- TRUE
      else missing <- c(missing, n)
    }
  }
  if (length(missing) && !is.null(missing_fn)) missing_fn(missing)
  which(if (include) matched else !matched)
}

# Reshape a flat numeric vector into a named list of R arrays/scalars following
# `variables` (column-major, first index fastest). Zero-length variables take
# their declared extents from `declared_dims` when provided. When `fold_tuples`
# is TRUE, tuple slot entries (`tp:1`, `g.1:2`) are folded under their base name
# via `tuple_init_value(..., natural = tuple_natural)`.
unflatten_variables <- function(values, variables, declared_dims = NULL,
                                fold_tuples = FALSE, tuple_natural = TRUE) {
  parameters <- names(variables)
  sizes <- vapply(variables, function(d) as.numeric(prod(d)), numeric(1))
  if (sum(sizes) != length(values))
    stop("model output dimensions do not match this fit", call. = FALSE)
  out <- vector("list", length(parameters))
  names(out) <- parameters
  end <- cumsum(sizes)
  raw <- unname(values)
  for (i in seq_along(parameters)) {
    block <- raw[end[i] - sizes[i] + seq_len(sizes[i])]
    dims <- variables[[i]]
    if (sizes[i] == 0 && !is.null(declared_dims) &&
        !is.null(declared_dims[[parameters[i]]]))
      dims <- declared_dims[[parameters[i]]]
    out[[i]] <- if (length(dims)) array(block, dim = dims) else block
  }
  if (!fold_tuples || !length(out)) return(out)
  bases <- variable_base(names(out))
  lapply(stats::setNames(nm = unique(bases)), function(base) {
    slots <- out[bases == base]
    if (identical(names(slots), base)) slots[[1L]] else
      tuple_init_value(slots, natural = tuple_natural)
  })
}

# Recover rectangular shapes from indexed column names, never from model source.
# Each group's coordinates must enumerate a complete array with its first
# index varying fastest. Supports tuple `:` column names (`tp:1`, `tp:2[1,2]`,
# `g[1:2]`, `g[1:2,3]`). Zero-length declarations leave no columns to recover.
stanfit_column_layout <- function(columns) {
  if (!is.character(columns) || anyNA(columns) || anyDuplicated(columns))
    stop("columns must be unique, nonmissing Stan names", call. = FALSE)
  idx <- "[1-9][0-9]*"
  seg <- paste0(idx, "(,", idx, ")*")
  pattern <- paste0(
    "^[A-Za-z][A-Za-z0-9_]*",
    "((:", idx, ")+(\\[", seg, "\\])?",
    "|\\[", seg, "(:", idx, "(,", idx, ")*)*\\])?$"
  )
  if (any(!grepl(pattern, columns)))
    stop("invalid Stan column name", call. = FALSE)
  # Parse each column into its runtime variable name (`base`) and its trailing
  # array index text (`""` for scalars or scalar tuple slots).
  has_bracket <- grepl("[", columns, fixed = TRUE)
  base <- columns
  index_text <- character(length(columns))
  if (any(has_bracket)) {
    sub_cols <- columns[has_bracket]
    has_colon <- grepl(":", sub_cols, fixed = TRUE)
    if (any(!has_colon)) {
      plain <- sub_cols[!has_colon]
      b_idx <- which(has_bracket)[!has_colon]
      base[b_idx] <- sub("\\[.*$", "", plain)
      index_text[b_idx] <- substr(plain, nchar(base[b_idx]) + 2L,
                                  nchar(plain) - 1L)
    }
    if (any(has_colon)) {
      tup <- sub_cols[has_colon]
      t_idx <- which(has_bracket)[has_colon]
      # Convert `g[1:2,3]` -> `g.1:2.3` and `tp:2[1,2]` -> `tp:2.1.2`.
      csv <- gsub(",", ".", sub("\\]$", "", sub("[", ".", tup, fixed = TRUE)),
                  fixed = TRUE)
      # Split after the last `:`: the first integer token is the tuple slot
      # index, and any remaining dot-separated tokens are the slot's array dims.
      pos <- regexpr(":[^:]*$", csv)
      head <- substr(csv, 1L, pos)
      tail <- substr(csv, pos + 1L, nchar(csv))
      has_dot <- grepl(".", tail, fixed = TRUE)
      slot_part <- ifelse(has_dot, sub("\\..*$", "", tail), tail)
      base[t_idx] <- paste0(head, slot_part)
      index_text[t_idx] <- ifelse(has_dot,
                                  gsub(".", ",", sub("^[^.]+\\.", "", tail),
                                       fixed = TRUE),
                                  "")
    }
  }
  parameters <- unique(base)
  dims <- vector("list", length(parameters))
  names(dims) <- parameters
  cursor <- 1L
  for (parameter in parameters) {
    positions <- which(base == parameter)
    if (!identical(positions, seq.int(cursor, length.out = length(positions))))
      stop("columns for '", parameter, "' must be contiguous", call. = FALSE)
    cursor <- cursor + length(positions)
    texts <- index_text[positions]
    if (identical(texts, "")) {
      dims[[parameter]] <- integer(0)
      next
    }
    if (any(!nzchar(texts)))
      stop("mixed scalar and indexed columns for '", parameter, "'", call. = FALSE)
    indices <- lapply(texts, function(text)
      suppressWarnings(as.integer(strsplit(text, ",", fixed = TRUE)[[1L]])))
    rank <- lengths(indices)
    if (length(unique(rank)) != 1L || anyNA(unlist(indices)))
      stop("invalid index dimensions for '", parameter, "'", call. = FALSE)
    coordinates <- matrix(unlist(indices), nrow = length(positions), byrow = TRUE)
    shape <- as.integer(apply(coordinates, 2L, max))
    if (prod(shape) != length(positions))
      stop("incomplete rectangular columns for '", parameter, "'", call. = FALSE)
    stride <- 1
    for (axis in seq_along(shape)) {
      expected <- (seq_along(positions) - 1L) %/% stride %% shape[axis] + 1L
      if (!all(coordinates[, axis] == expected))
        stop("columns for '", parameter, "' are not in Stan column order",
             call. = FALSE)
      stride <- stride * shape[axis]
    }
    dims[[parameter]] <- shape
  }
  list(parameters = parameters, dimensions = dims)
}
