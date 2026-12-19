# The user-facing API: compile a model, sample it, summarize it.

prep_data_frames <- function(x) {
  if (is.data.frame(x)) return(data.matrix(x))
  if (is.list(x)) {
    for (i in seq_along(x)) {
      if (is.list(x[[i]])) x[[i]] <- prep_data_frames(x[[i]])
    }
  }
  x
}

# Stan's JSON data format, written without a JSON dependency: the values
# are numbers, strings, and arrays nested to any depth, a small enough
# grammar to emit directly. data_to_json() first applies the rules that
# need the declarations; the rules here follow cmdstanr's write_stan_json: a
# factor goes out as its integer codes, a data frame as data.matrix() makes
# it, a logical as 1 or 0, and a list as an array of its elements, whatever
# its names. The one exception is a list named "1", "2", ..., which is a
# tuple. An R array goes out with its first index outermost, the way Stan's
# JSON reader nests it, so a matrix is an array of rows. NaN goes out as
# Stan's NaN, but NA is an error, as in cmdstanr.
to_json <- function(x) {
  .Call("stanli_r_to_json", prep_data_frames(x))
}

# The data list as cmdstanr 1.0's write_stan_json() writes it, using each
# variable's declaration (`declarations`, from the MIR): a tuple from a
# list, a factor only for an int, and a list as an array otherwise. Unlike
# cmdstanr, a non-integer value for an int is passed on for the runtime to
# reject, as CmdStan does, and NaN goes out as Stan's NaN. A runtime that
# cannot give the declarations gets the data written without them.
data_to_json <- function(data, declarations) {
  if (is.null(declarations) || !length(data) || is.null(names(data)))
    return(to_json(data))
  for (name in names(data)) {
    if (is.na(name) || !nzchar(name)) next
    data[name] <- list(declared_value(data[[name]], name,
                                      declarations[[name]]))
  }
  to_json(data)
}

declared_value <- function(var, name, declaration) {
  if (is.null(var)) stop("Variable '", name, "' is NULL.", call. = FALSE)
  if (is.list(declaration$type))
    return(declared_tuple(var, name, declaration))
  if (!(is.numeric(var) || is.factor(var) || is.logical(var) ||
        is.complex(var) || is.data.frame(var) || is.list(var)))
    stop("Variable '", name, "' is of invalid type.", call. = FALSE)
  is_factor <- is.factor(var) ||
    (is.data.frame(var) && any(vapply(var, is.factor, logical(1))))
  if (identical(declaration$type, "int")) {
    if (is.factor(var)) var <- as.integer(var)
  } else if (!is.null(declaration) && is_factor) {
    stop("A factor was supplied for '", name, "', which is declared as '",
         declaration$type, "'.", call. = FALSE)
  }
  if (is.data.frame(var)) {
    invalid <- !vapply(var, function(column) is.numeric(column) ||
                         is.factor(column) || is.logical(column), logical(1))
    if (any(invalid))
      stop("Variable '", name, "' has columns of invalid type: ",
           paste(names(var)[invalid], collapse = ", "), ".", call. = FALSE)
    var <- data.matrix(var)
  } else if (is.list(var)) {
    # Not a tuple, so an array of the elements whatever their names.
    var <- unname_lists(var)
  }
  var
}

unname_lists <- function(x) {
  if (!is.list(x) || is.data.frame(x)) return(x)
  lapply(unname(x), unname_lists)
}

# A tuple is a list of its parts, by position; a list named "1", "2", ...
# in another order is put in order first. An array of tuples is a list of
# tuples with a dim, which holds them first index fastest, or nested lists
# with the first index outermost.
declared_tuple <- function(var, name, declaration) {
  if (!is.list(var) || is.data.frame(var))
    stop("Variable '", name, "' is declared as a tuple and must be a list.",
         call. = FALSE)
  rank <- declaration$dimensions
  if (rank > 0) {
    element <- list(type = declaration$type, dimensions = 0L)
    cells <- if (!is.null(dim(var)) && length(dim(var)) == rank) {
      list(values = lapply(seq_along(var), function(k) var[[k]]),
           dims = dim(var))
    } else {
      nested_cells(var, rank, name)
    }
    values <- lapply(cells$values, declared_tuple, name = name,
                     declaration = element)
    return(reader_nest(values, cells$dims))
  }
  parts <- declaration$type
  if (length(var) != length(parts))
    stop("Variable '", name, "' is a tuple with ", length(parts),
         " elements, but ", length(var), " were supplied.", call. = FALSE)
  if (!is.null(names(var)) &&
      setequal(names(var), as.character(seq_along(var))) &&
      !anyDuplicated(names(var)))
    var <- var[as.character(seq_along(var))]
  out <- lapply(seq_along(var), function(k)
    declared_value(var[[k]], paste0(name, ":", k), parts[[k]]))
  names(out) <- as.character(seq_along(out))
  out
}

# The cells of `rank` levels of nested lists, first index fastest, and the
# extents of those levels.
nested_cells <- function(var, rank, name) {
  dims <- integer(rank)
  values <- list()
  index <- list()
  walk <- function(x, level, at) {
    if (level > rank) {
      values[[length(values) + 1L]] <<- x
      index[[length(index) + 1L]] <<- at
      return(invisible())
    }
    if (!is.list(x) || is.data.frame(x))
      stop("Variable '", name, "' must be ", rank,
           " levels of lists of tuples.", call. = FALSE)
    if (dims[level] == 0L) dims[level] <<- length(x)
    if (length(x) != dims[level])
      stop("Variable '", name, "' is a ragged array of tuples.", call. = FALSE)
    for (i in seq_along(x)) walk(x[[i]], level + 1L, c(at, i))
  }
  walk(var, 1L, integer())
  if (!length(values)) return(list(values = list(), dims = dims))
  strides <- col_major_strides(dims)
  serial <- vapply(index, function(at) sum((at - 1L) * strides), numeric(1))
  list(values = values[order(serial)], dims = dims)
}

# The step between neighbours along each axis of an array stored with its
# first index fastest, as Stan stores arrays.
col_major_strides <- function(dims) cumprod(c(1, utils::head(dims, -1L)))

# Array-index steps such as "[1,2]" as an integer matrix, one row per key:
# the dims that the keys span, and the order that puts the keys first index
# fastest.
parse_bracket_indices <- function(keys) {
  index <- do.call(rbind, lapply(strsplit(gsub("\\[|\\]", "", keys), ",",
                                          fixed = TRUE), as.integer))
  dims <- as.integer(apply(index, 2L, max))
  list(dims = dims,
       order = order(as.vector((index - 1L) %*% col_major_strides(dims))))
}

# An array of tuples nested as the JSON reader expects it. The reader, like
# CmdStan's, takes the elements in the order that it visits them as the
# array's elements first index fastest, so element k of `values`, counted
# first index fastest, goes at the k-th place that the reader visits.
reader_nest <- function(values, dims) {
  visit <- function(offset, level) {
    if (level > length(dims)) return(values[[offset + 1L]])
    stride <- prod(dims[-seq_len(level)])
    lapply(seq_len(dims[level]) - 1L, function(a)
      visit(offset + a * stride, level + 1L))
  }
  if (!length(values)) return(list())
  visit(0, 1L)
}

read_utf8_file <- function(path) {
  size <- file.info(path)$size
  if (is.na(size))
    stop("could not read UTF-8 file: ", path, call. = FALSE)
  value <- rawToChar(readBin(path, "raw", n = size))
  Encoding(value) <- "UTF-8"
  value
}

#' Compile a Stan model
#'
#' @param file Path to a `.stan` file.
#' @param code Model source, as an alternative to `file`.
#' @param data A named list of data, or a path to a JSON data file. A list
#'   is written from the data block's declarations, as cmdstanr 1.0's
#'   `write_stan_json()` writes it. An R array of any rank is written with its
#'   first index outermost, so a matrix is an array of rows. A list is an
#'   array of its elements, whatever its names, so `array[K] vector[N]` can
#'   be a list of K vectors, a K x N matrix or `split(x, g)`. A tuple is a
#'   list of its parts, named or not. An array of tuples is a list of tuples,
#'   with a dim for more than one array dimension, or nested lists with the
#'   first index outermost. A factor is written as its integer codes, and is
#'   an error for a variable that is not declared `int`. A data frame is
#'   written as `data.matrix()` makes it and a logical as 1 or 0. `NA` is an
#'   error; `NaN` is Stan's NaN. A non-integer value for an `int` is an
#'   error, as in CmdStan, where cmdstanr truncates it. Zero-length extents
#'   are kept.
#'
#'   The dims of each value must match its declaration, except that extents
#'   of 1 may be added or left out, because R drops and adds them: a
#'   length-1 vector works for `vector[1]` or `array[1] real`, `scale(x)`
#'   for `vector[N]`, `list(1, 2, 3)` for `array[3] vector[1]`, and
#'   `array(x, 1)` for a `real`. A transposed matrix or a flat vector for a
#'   matrix is an error, as in CmdStan.
#' @param mir Portable MIR text from stanli's compiler, for example the
#'   output of `stanli-compile` or Python's `stan_to_mir()`, for a build
#'   without the embedded compiler. Rarely needed. Stock stanc's MIR is
#'   refused.
#' @param threads_per_chain Positive thread count for eligible native `reduce_sum`
#'   calls. Defaults to 1. The model is compiled for this count, and
#'   [sample_model()], optimization, the approximate methods and direct
#'   gradients all use it.
#'   To run with another count, build a new model with `stanli_model()`.
#'   Requires a thread-safe runtime for values above 1.
#' @param seed Optional model-construction seed (a nonnegative integer, or
#'   `NULL` to draw one from R's RNG when `transformed data` draws random
#'   numbers). Models whose `transformed data` has no RNG calls never touch
#'   `.Random.seed` when `seed` is `NULL`, and an explicit `seed` always
#'   leaves `.Random.seed` untouched. [sample_model()] and [optimize_model()]
#'   forward their own `seed` here when transformed data drew from it,
#'   rebuilding the model for that run, so one seed governs a whole run as
#'   it does in CmdStan. The rebuilt model is the one the fit carries as
#'   `fit$model`; the object passed in is unchanged. A rebuilt model keeps
#'   the `threads_per_chain` it was built with.
#' @param include_paths Character vector of directories searched in order for
#'   Stan `#include` files, followed by the directory containing `file` (or the
#'   current directory for `code`). Nested includes use the same search path.
#'   Included source is compiled once and retained when sampling rebuilds the
#'   model, even if the files later change or move. Ignored when `mir` is supplied.
#' @param allow_interpreter `FALSE` makes it an error, naming the parts, when
#'   part of the model has no compiled path and would run through the much
#'   slower MIR interpreter. Defaults to `TRUE`.
#' @param parallel_blas `TRUE` lets this model's large dense operations, which
#'   the macOS runtime on Apple silicon runs through Apple's Accelerate on
#'   macOS 15 or later, use Accelerate's own threads while the chains that
#'   run in parallel leave cores free. With it on, results can differ from
#'   those with it off by rounding: in our tests the threaded matrix
#'   products, symmetric products, Cholesky factorization and inverse from a
#'   Cholesky factor did. Whether a call uses threads depends on how many
#'   chains run in parallel, so results can also change with that number.
#'   Defaults to `FALSE`, which runs each such operation on one thread with
#'   the same result in every run. Elsewhere it does nothing.
#' @return An object of class `stanli_model` whose `columns` name every
#'   output the way the posterior package reads them, `theta[1,2]` for an
#'   indexed value. Warns, naming the part and the
#'   reason, when part of the model has no compiled path and runs through
#'   the much slower MIR interpreter; with `allow_interpreter = FALSE` (or the
#'   environment variable `STANLI_NO_INTERPRETER` set) that is an error
#'   instead. Either message is what to include in a bug report.
#' @section Numerical stability:
#'   The model's log density and gradient are accurate to within the
#'   tolerances documented in \link{stanli_testing}, not bit for bit: their
#'   last bits can change between stanli versions, compilers and CPUs. Test
#'   them with \code{\link{stanli_check_log_prob_close}()} rather than
#'   exact equality.
#' @seealso \link{stanli_testing} for the numerical stability contract and
#'   the helpers that downstream tests must use.
#' @export
stanli_model <- function(file = NULL, code = NULL, data = NULL, mir = NULL,
                         seed = NULL, threads_per_chain = 1, include_paths = NULL,
                         allow_interpreter = TRUE,
                         parallel_blas = FALSE) {
  seed_omitted <- is.null(seed)
  if (!seed_omitted) check_integer(seed, "seed", min = 0L)
  check_integer(threads_per_chain, "threads_per_chain", min = 1L)
  check_flag(allow_interpreter, "allow_interpreter")
  check_flag(parallel_blas, "parallel_blas")
  load_runtime()
  source_file <- NULL
  if (is.null(mir)) {
    if (is.null(code)) {
      if (is.null(file)) stop("provide file, code or mir", call. = FALSE)
      code <- read_utf8_file(file)
      source_file <- file
    }
    # Compile once, to MIR, so that the data can be written from its
    # declarations; the model is then built from that MIR. A runtime
    # without the embedded compiler uses stanli-compile beside it or the
    # bundled JavaScript compiler.
    mir <- compile_stan_mir(code, include_paths, file = source_file,
                            model_only = TRUE)
  }
  data_json <- if (is.null(data)) {
    "{}"
  } else if (is.character(data) && length(data) == 1 && file.exists(data)) {
    read_utf8_file(data)
  } else if (is.character(data) && length(data) == 1) {
    if (looks_like_path(data)) stop("data file not found: ", data, call. = FALSE)
    data
  } else {
    data_to_json(as.list(data), .Call("stanli_r_data_declarations", mir))
  }
  if (seed_omitted) {
    has_r_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    old_r_seed <- if (has_r_seed) {
      get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    }
    initial_seed <- resolve_run_seed(NULL)
  } else {
    initial_seed <- seed
  }
  model <- with_commit_note(build_model(
    mir, data_json, initial_seed,
    model_name = if (is.null(file)) "stanli_model" else
      tools::file_path_sans_ext(basename(file)),
    model_code = if (is.null(code)) character(0) else code,
    threads_per_chain = threads_per_chain,
    allow_interpreter = allow_interpreter,
    parallel_blas = parallel_blas))
  if (seed_omitted && !.Call("stanli_r_transformed_data_rng", model$ptr)) {
    if (has_r_seed) {
      assign(".Random.seed", old_r_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }
  note <- .Call("stanli_r_warnings", model$ptr)
  if (nzchar(note)) warning(note, call. = FALSE)
  model
}

#' Check Stan code for syntax and type errors
#'
#' Runs the Stan compiler front end on the code and nothing else: no data is
#' needed and no model is built.
#'
#' @param code Stan model source.
#' @param include_paths Directories searched for `#include` files, as in
#'   [stanli_model()].
#' @return `TRUE`, invisibly. An invalid program is an error carrying the
#'   compiler's message.
#' @export
stanli_check_syntax <- function(code, include_paths = NULL) {
  if (!is.character(code) || length(code) != 1L || is.na(code))
    stop("code must be a single string of Stan source", call. = FALSE)
  compile_stan_mir(code, include_paths)
  invisible(TRUE)
}

# Stan source to MIR, through the embedded compiler when the runtime has one
# and stanc_mir() otherwise. include_paths are the caller's, unresolved;
# a caller that has already resolved them passes the result as `paths`.
compile_stan_mir <- function(code, include_paths = NULL, file = NULL,
                             model_only = FALSE,
                             paths = resolve_include_paths(code, include_paths,
                                                           file)) {
  force(paths)
  load_runtime()
  with_commit_note(if (has_embedded_stanc())
    embedded_mir(code, paths, file, model_only = model_only) else
    stanc_mir(code, include_paths = paths, file = file,
              model_only = model_only))
}

has_embedded_stanc <- function() .Call("stanli_r_has_embedded_stanc")

embedded_mir <- function(code, paths, file, model_only = FALSE) {
  mir <- .Call("stanli_r_stan_to_mir", code, paths, file, model_only)
  warn_compiler_messages(attr(mir, "messages", exact = TRUE))
  attr(mir, "messages") <- NULL
  mir
}

looks_like_path <- function(x) {
  !grepl("{", x, fixed = TRUE) &&
    (grepl("\\.json$", x, ignore.case = TRUE) || grepl("[/\\\\]", x))
}

# The whole object, from its source: everything a `stanli_model` carries
# besides the source is derived from the handle, so a rebuild under another
# seed must recompute all of it. Transformed data can size a parameter
# (`int k = poisson_rng(3);` then `vector[k] mu;`), which changes the free
# vector length and the columns along with the draws.
build_model <- function(mir, data_json, seed,
                        model_name = "stanli_model", model_code = character(0),
                        threads_per_chain = 1,
                        allow_interpreter = TRUE,
                        whitening = NULL, parallel_blas = FALSE) {
  ptr <- .Call("stanli_r_model_new", mir, data_json,
               as.numeric(seed), as.integer(threads_per_chain),
               allow_interpreter, parallel_blas)
  if (!is.null(whitening)) ptr <- apply_whitening(ptr, whitening)
  variables <- runtime_variables(ptr, parameters = FALSE)
  structure(list(ptr = ptr,
                 n_unconstrained = .Call("stanli_r_n_unconstrained", ptr),
                 columns = variable_columns(variables),
                 variables = variables,
                 model_name = model_name,
                 model_code = model_code,
                 source = list(code = mir, data_json = data_json,
                               is_mir = TRUE),
                 seed = seed, threads_per_chain = threads_per_chain,
                 allow_interpreter = allow_interpreter,
                 parallel_blas = parallel_blas,
                 reduce_sum_count = .Call("stanli_r_reduce_sum_count", ptr),
                 reduce_sum_fallbacks =
                   .Call("stanli_r_reduce_sum_fallbacks", ptr),
                 whitening = whitening,
                 cache = new.env(parent = emptyenv())),
            class = "stanli_model")
}

# The thread count of a run is the model's own. A different count passed to
# sample_model() or sample_more() is deprecated but still rebuilds the model.
run_threads <- function(model, threads_per_chain, caller) {
  if (is.null(threads_per_chain)) return(model$threads_per_chain)
  check_integer(threads_per_chain, "threads_per_chain", min = 1L)
  if (threads_per_chain != model$threads_per_chain)
    warning(warningCondition(paste0(
      "threads_per_chain in ", caller, "() is deprecated. Build the model ",
      "with stanli_model(threads_per_chain = ", threads_per_chain, ") ",
      "instead. This run rebuilds the model with ", threads_per_chain,
      if (threads_per_chain == 1) " thread." else " threads."),
      class = "deprecatedWarning"))
  threads_per_chain
}

# Resolve an optional run seed. NULL draws one from R's RNG (advancing
# .Random.seed by one draw so set.seed() makes omitted-seed runs
# reproducible); an explicit seed is validated without touching .Random.seed.
resolve_run_seed <- function(seed) {
  if (is.null(seed)) return(sample.int(.Machine$integer.max, 1L))
  check_integer(seed, "seed", min = 0L)
  seed
}

# CmdStan builds the model under the run seed, so transformed data that
# draws from it follows that seed. Rebuild for this run only when a draw
# happened and the seed differs, or when a deprecated thread count differs.
# The rebuilt model is what the run uses and what the fit carries as
# `fit$model`; the caller's own object is a value and keeps its seed.
with_run_seed <- function(model, seed, threads_per_chain = model$threads_per_chain) {
  if (!.Call("stanli_r_transformed_data_rng", model$ptr)) seed <- model$seed
  if (seed == model$seed && threads_per_chain == model$threads_per_chain)
    return(model)
  build_model(model$source$code, model$source$data_json,
              seed, model$model_name, model$model_code,
              threads_per_chain,
              !isFALSE(model$allow_interpreter), whitening = model$whitening,
              parallel_blas = isTRUE(model$parallel_blas))
}

# The declared variables behind a model's columns, from the runtime: a named
# list of dims, first index fastest.
runtime_variables <- function(ptr, parameters) {
  v <- .Call("stanli_r_variables", ptr, parameters)
  stats::setNames(v$dims, v$name)
}

# Column names in Stan's order, `theta[1,2]` for an element. Tuple columns
# follow cmdstanr's repair of the CmdStan CSV name: `g.1:2.3` is `g[1:2,3]`.
variable_columns <- function(variables) {
  csv <- unlist(lapply(names(variables), function(name) {
    dims <- variables[[name]]
    if (!length(dims)) return(name)
    if (prod(dims) == 0) return(character(0))
    index <- as.matrix(expand.grid(lapply(dims, seq_len)))
    paste0(name, ".", apply(index, 1L, paste, collapse = "."))
  }), use.names = FALSE)
  indexed <- grepl(".", csv, fixed = TRUE)
  csv[indexed] <- paste0(gsub(".", ",", sub(".", "[", csv[indexed], fixed = TRUE),
                              fixed = TRUE), "]")
  csv
}

# The variable each column belongs to.
column_variables <- function(variables) {
  rep(names(variables), vapply(variables, function(d) as.integer(prod(d)),
                               integer(1)))
}

# How a fit's columns map to the model's variables: `col_vars` names the
# variable of each column, and `variables` keeps the variables that have
# columns. When a variable has only some of its columns, as after a filtered
# read of CSV output, `rebuild` makes the layout again from the column names
# themselves, and col_vars then follows that layout. Without `rebuild`,
# col_vars always names the model's variables (NA for a column the model does
# not have), as extract() and summary() need for element subsets.
fit_column_variables <- function(variables, columns, rebuild = TRUE) {
  all_col_vars <- as.character(column_variables(variables))
  all_cols <- as.character(variable_columns(variables))
  if (identical(columns, all_cols))
    return(list(variables = variables, col_vars = all_col_vars))
  col_vars <- all_col_vars[match(columns, all_cols)]
  present <- unique(col_vars[!is.na(col_vars)])
  whole <- !anyNA(col_vars) && all(vapply(present, function(v)
    identical(columns[col_vars == v], all_cols[all_col_vars == v]),
    logical(1)))
  if (whole || !rebuild)
    return(list(variables = variables[present], col_vars = col_vars))
  variables <- stanfit_column_layout(columns)$dimensions
  list(variables = variables,
       col_vars = as.character(column_variables(variables)))
}

# The runtime gives each slot of a tuple as a variable (`tp:2`, `g.1:1`);
# the variable a user names is the base before the first `.` or `:`.
variable_base <- function(names) sub("[.:].*$", "", names)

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
  bases <- variable_base(names(variables))
  groups <- lapply(unique(bases), function(base) {
    slots <- names(variables)[bases == base]
    if (identical(slots, base)) return(variables[[base]])
    first <- vapply(slots, function(s) tuple_steps(s)[1L], "")
    if (!startsWith(first[1L], "[")) return(integer(0))
    parse_bracket_indices(first)$dims
  })
  stats::setNames(groups, unique(bases))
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

#' @export
print.stanli_model <- function(x, ...) {
  cat("<stanli model:", x$n_unconstrained, "unconstrained parameters,",
      length(x$columns), "columns>\n")
  invisible(x)
}

#' Log density and gradient
#'
#' @param model A `stanli_model`.
#' @param q A point on the unconstrained scale.
#' @return A list with `lp` and `grad`.
#' @export
log_prob_grad <- function(model, q) {
  .Call("stanli_r_grad", model$ptr, as.double(q))
}

#' Log density at many points
#'
#' The log density of [log_prob_grad()] at every row of `q`, evaluated by the
#' runtime on `cores` native threads of this R process. Nothing is forked, so
#' this is safe for models that run threads of their own (`threads_per_chain`,
#' `reduce_sum` or `parallel_blas`), and it works the same way on Windows.
#' Each value has the same bits as one evaluation at that point, whatever
#' `cores` is. (With `parallel_blas = TRUE` the results can differ by rounding,
#' as [stanli_model()] describes.)
#'
#' @param model A `stanli_model`.
#' @param q A matrix of points on the unconstrained scale, one per row, with
#'   one column per unconstrained parameter. A vector is one point.
#' @param jacobian `TRUE` (default) for the density of [log_prob_grad()], with
#'   the Jacobian of the parameter transforms. `FALSE` leaves it out, as
#'   CmdStan's `jacobian = false` does; a model with Jacobian terms compiles
#'   its density without them the first time it is asked.
#' @param cores The number of threads, at least 1. The runtime uses no more
#'   threads than there are points, and one in a build without threads (see
#'   [stanli_thread_safe()]).
#' @return A numeric vector with one log density per row of `q`. A point
#'   where the model rejects the parameters or cannot be evaluated has `-Inf`,
#'   and a warning gives the number of such points and the first message.
#' @export
log_prob_batch <- function(model, q, jacobian = TRUE, cores = 1L) {
  if (!model_is_live(model))
    stop("model must be a live stanli_model", call. = FALSE)
  check_flag(jacobian, "jacobian")
  check_integer(cores, "cores", min = 1L)
  res <- log_prob_batch_raw(model, q, jacobian, cores)
  failed <- which(res$status != 0L)
  if (length(failed))
    warning(length(failed), " of ", length(res$lp), " points could not be ",
            "evaluated and have log density -Inf. The first, point ",
            failed[[1L]], ": ", res$message, call. = FALSE)
  res$lp
}

# stanli_log_prob_batch on the rows of q. A list of lp, status and message.
log_prob_batch_raw <- function(model, q, jacobian = TRUE, cores = 1L) {
  n <- model$n_unconstrained
  if (!is.matrix(q)) {
    if (!is.numeric(q) || length(q) != n)
      stop("q must be a matrix with ", n, " columns or a vector of ", n,
           " values", call. = FALSE)
    q <- matrix(q, nrow = 1L)
  }
  if (!is.numeric(q) || ncol(q) != n)
    stop("q must be a matrix with ", n, " columns", call. = FALSE)
  # The runtime reads one point after another, which is R's column order of
  # the transpose.
  points <- t(unname(q))
  storage.mode(points) <- "double"
  .Call("stanli_r_log_prob_batch", model$ptr, points, jacobian,
        as.integer(cores))
}

#' Log density, gradient and Hessian
#'
#' The density and gradient of [log_prob_grad()] plus the Hessian at `q`. The
#' Hessian is Stan's finite-difference Hessian of the gradient, the routine
#' behind its Laplace approximation, so it costs `1 + 2n` gradient evaluations
#' for `n` unconstrained parameters and carries finite-difference error.
#'
#' @param model A `stanli_model`.
#' @param q A point on the unconstrained scale.
#' @return A list with `lp`, `grad` and `hessian`, an `n` x `n` symmetric
#'   matrix.
#' @export
log_prob_hessian <- function(model, q) {
  res <- .Call("stanli_r_hessian", model$ptr, as.double(q))
  algorithm_interrupt(res, "Hessian evaluation")
  res
}

#' Names of a model's parameters
#'
#' The variables declared in the `parameters` block, in declaration order.
#' Transformed parameters and generated quantities are not included, so this is
#' the set of names [unconstrain()] accepts.
#'
#' @param model A `stanli_model`.
#' @param scalars `FALSE` returns one name per declared variable (`"sigma"`).
#'   `TRUE` returns one name per scalar element in Stan's column order
#'   (`"sigma[1]"`, `"sigma[2]"`, `"B[2,3]"`), as `model$columns` and draw
#'   columns spell them.
#' @return A character vector.
#' @export
parameter_names <- function(model, scalars = FALSE) {
  if (!inherits(model, "stanli_model"))
    stop("model must be a stanli_model", call. = FALSE)
  check_flag(scalars, "scalars")
  variables <- runtime_variables(model$ptr, parameters = TRUE)
  if (scalars) variable_columns(variables) else unique(variable_base(names(variables)))
}

#' Starting values on the constrained scale, as the free vector
#'
#' Unless `partial = TRUE`, every declared parameter must appear, at its
#' declared size. A missing,
#' unknown, wrong-length, or out-of-support value is an error naming the
#' parameter. Each value has its declared shape: a matrix as an R matrix.
#' As for data, extents of 1 may
#' be added or left out, so a length-1 R vector works for `vector[1]` and a
#' 1 x 1 matrix for a `real`. A flat vector for a matrix is an error. A
#' zero-size parameter may be left out or given any empty value, such as
#' `matrix(0, 0, 3)` or `list()`. A list is written from the parameter
#' declarations, as data is (see [stanli_model()]): a tuple is a list of its
#' parts, named or not, and an array of tuples a list of tuples, with a dim
#' for more than one array dimension, or nested lists.
#'
#' The result is what `sample_model(init = )` and `optimize_model(init = )`
#' take, so unconstraining is a step per starting point rather than a second
#' kind of argument.
#'
#' @param model A `stanli_model`.
#' @param values A named list of constrained starting values, or a JSON
#'   string in CmdStan's data format.
#' @param partial `TRUE` allows `values` to leave parameters out. Each one
#'   left out starts where Stan would start it: at the constrained image of a
#'   point drawn uniformly in `(-init_radius, init_radius)` on the
#'   unconstrained scale. Only for a list, not a JSON string. A tuple parameter
#'   is either omitted as a whole or supplied with all of its elements.
#' @param init_radius Radius of that draw.
#' @param seed Seed for that draw. `NULL` uses, and advances, R's random
#'   stream; a number leaves the stream untouched.
#' @param ignore_unknown `TRUE` drops the entries of a `values` list whose names
#'   are not declared parameters, as RStan does with transformed parameters,
#'   generated quantities and other extra entries, instead of refusing them.
#'   See [parameter_names()]. Only for a list, not a JSON string.
#' @return A numeric vector of length `model$n_unconstrained`.
#' @export
unconstrain <- function(model, values, partial = FALSE, init_radius = 2,
                        seed = NULL, ignore_unknown = FALSE) {
  check_flag(partial, "partial")
  check_flag(ignore_unknown, "ignore_unknown")
  if (ignore_unknown) {
    if (!is.list(values))
      stop("ignore_unknown needs values as a list", call. = FALSE)
    check_start_names(values)
    values <- values[names(values) %in% parameter_names(model)]
  }
  declarations <- if (is.list(values)) parameter_declarations(model)
  if (partial && is.list(values)) {
    check_start_names(values)
    check_number(init_radius, "init_radius", min = 0,
                 msg = "init_radius must be finite and nonnegative")
    if (!all(required_parameter_names(model) %in% names(values))) {
      fallback_q <- if (is.null(seed)) {
        stats::runif(model$n_unconstrained, -init_radius, init_radius)
      } else {
        preserve_random_seed({
          set.seed(seed)
          stats::runif(model$n_unconstrained, -init_radius, init_radius)
        })
      }
      json <- data_to_json(values, declarations)
      return(.Call("stanli_r_unconstrain_inits_partial", model$ptr, json,
                   fallback_q))
    }
  }
  json <- if (is.character(values) && length(values) == 1) {
    values
  } else {
    data_to_json(values, declarations)
  }
  .Call("stanli_r_unconstrain_inits", model$ptr, json)
}

# The parameters block's declarations, read from the model's MIR once and
# kept with the model, or NULL for a model or runtime without them.
parameter_declarations <- function(model) {
  cache <- model$cache
  if (is.environment(cache) && exists("parameters", envir = cache,
                                      inherits = FALSE))
    return(get("parameters", envir = cache))
  found <- if (isTRUE(model$source$is_mir))
    .Call("stanli_r_parameter_declarations", model$source$code)
  if (is.environment(cache)) assign("parameters", found, envir = cache)
  found
}

# Fill the parameters a starting list leaves out the way Stan does: draw every
# unconstrained coordinate uniformly in (-init_radius, init_radius), map that
# point to the constrained scale, and keep its values for the parameters that
# were not given. The result names every parameter with elements.
# Declared parameter names that have at least one element (zero-size parameters
# need no starting value and do not make a list partial).
required_parameter_names <- function(model) {
  vars <- runtime_variables(model$ptr, parameters = TRUE)
  nonzero <- vapply(vars, function(d) length(d) == 0L || prod(d) > 0,
                    logical(1))
  unique(variable_base(names(vars)[nonzero]))
}

check_start_names <- function(values) {
  if (length(values) && (is.null(names(values)) || anyNA(names(values)) ||
      any(!nzchar(names(values))) || anyDuplicated(names(values))))
    stop("starting values must be a list with unique parameter names",
         call. = FALSE)
}

preserve_random_seed <- function(expr) {
  env <- globalenv()
  had <- exists(".Random.seed", envir = env, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = env)
  on.exit(if (had) assign(".Random.seed", old, envir = env) else
    if (exists(".Random.seed", envir = env, inherits = FALSE))
      rm(".Random.seed", envir = env))
  expr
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

# The seed for the random parameters that chain `chain`'s init leaves out:
# seed + chain (plus an attempt stride when retrying), wrapped onto
# 0..integer.max so that every seed in that range maps to a distinct value and
# none overflows.
init_draw_seed <- function(seed, chain, attempt = 1L)
  as.integer((as.double(seed) + chain + 1000003 * (attempt - 1)) %%
               (as.double(.Machine$integer.max) + 1))

# Resolve constrained starting values (single list, per-chain list, or
# function(chain_id)) into a chains x n_unconstrained matrix. When `retry` is
# TRUE (rstan's contract), each chain verifies that log_prob and grad are
# finite and redraws omitted parameters up to `max_attempts` times.
resolve_constrained_inits <- function(
    model, init, chains, seed, init_radius = 2, chain_id = 1L,
    retry = FALSE, max_attempts = 100L, allow_empty_unnamed = FALSE,
    per_chain_msg = "init must supply one named list per chain",
    list_msg = "init must supply a named list of parameters") {
  n <- as.integer(model$n_unconstrained)
  ids <- as.integer(chain_id) + (seq_len(chains) - 1L)
  if (is.function(init)) {
    takes_id <- "chain_id" %in% names(formals(init))
    supply <- function(k) if (takes_id) init(chain_id = ids[k]) else init()
  } else {
    per_chain <- is.list(init) && is.null(names(init)) &&
      (!allow_empty_unnamed ||
         (length(init) > 0L && all(vapply(init, is.list, logical(1)))))
    if (per_chain) {
      if (length(init) != chains || !all(vapply(init, is.list, logical(1))))
        stop(per_chain_msg, call. = FALSE)
      supply <- function(k) init[[k]]
    } else {
      supply <- function(k) init
    }
  }
  declared <- if (retry) required_parameter_names(model)
  starts <- matrix(0, nrow = chains, ncol = n)
  for (k in seq_len(chains)) {
    values <- supply(k)
    nm <- names(values)
    bad_names <- if (allow_empty_unnamed) {
      !is.list(values) ||
        (length(values) > 0L &&
           (is.null(nm) || anyNA(nm) || any(!nzchar(nm)) || anyDuplicated(nm)))
    } else {
      !is.list(values) || is.null(nm) || anyNA(nm) || any(!nzchar(nm)) ||
        anyDuplicated(nm)
    }
    if (bad_names) stop(list_msg, call. = FALSE)
    if (!retry) {
      starts[k, ] <- unconstrain(
        model, values, partial = TRUE, init_radius = init_radius,
        seed = init_draw_seed(seed, k), ignore_unknown = TRUE)
    } else {
      complete <- all(declared %in% nm)
      attempts <- if (complete || init_radius == 0) 1L else max_attempts
      reason <- NULL
      chosen <- NULL
      for (attempt in seq_len(attempts)) {
        draw_seed <- init_draw_seed(seed, k, attempt)
        outcome <- tryCatch({
          q <- unconstrain(model, values, partial = TRUE,
                           init_radius = init_radius, seed = draw_seed,
                           ignore_unknown = TRUE)
          val <- log_prob_grad(model, q)
          if (is.finite(val$lp) && all(is.finite(val$grad))) q else
            "the log density or its gradient is not finite"
        }, error = function(e) conditionMessage(e))
        if (is.numeric(outcome)) {
          chosen <- outcome
          break
        }
        reason <- outcome
      }
      if (is.null(chosen))
        stop("No usable starting values in ", attempts, " attempt",
             if (attempts != 1L) "s", " for chain ", k, ": ", reason,
             call. = FALSE)
      starts[k, ] <- chosen
    }
  }
  starts
}

#' Sample a model with NUTS
#'
#' Four chains by default, run in parallel: R-hat needs more than one
#' chain, and a single-chain run cannot be checked for convergence at
#' all. Chain `c` of the run uses CmdStan's stream for
#' `(seed, chain_id + c - 1)`.
#'
#' @param model A `stanli_model`.
#' @param chains,seed,warmup,samples,thin Sampler configuration. When `seed`
#'   is `NULL` (default), a seed is drawn from R's RNG (advancing
#'   `.Random.seed` by one draw so `set.seed()` makes runs reproducible); an
#'   explicit `seed` leaves `.Random.seed` untouched. `seed` is also the
#'   model-construction seed for this run when transformed data draws from
#'   it; see [stanli_model()].
#' @param delta Target acceptance statistic.
#' @param max_depth Maximum treedepth.
#' @param save_warmup Keep the warmup draws.
#' @param init Optional starting point on the UNCONSTRAINED scale: one
#'   vector shared by every chain, or a matrix with one row per chain.
#'   Start from constrained values by passing them through
#'   [unconstrain()] first -- one scale here means one contract for what
#'   a start is.
#' @param init_radius Random inits are drawn uniform(-r, r); 0 starts at
#'   the origin.
#' @param pathfinder_init Optional named list enabling Pathfinder-generated
#'   starts. An empty list uses defaults; supported entries are
#'   `num_iterations` (1000), `num_elbo_draws` (25), `history_size` (5), and
#'   Pathfinder's own `init_radius` (2). Uses `seed`, returns one start per
#'   chain, and cannot be combined with `init`. Single-path Pathfinder does
#'   not perform PSIS resampling.
#' @param chain_id Id of the first chain, a positive integer, default 1.
#'   Chain `c` of the run is labelled `chain_id + c - 1` and uses that id's
#'   random stream, as in CmdStan. A run of chains 1 to 4 gives the same
#'   draws, chain for chain, as four one-chain runs with `chain_id = 1:4` and
#'   the same `seed`. With `pathfinder_init` the starts of all chains come from
#'   one Pathfinder run seeded by the first chain's id, so that equality does
#'   not hold.
#' @param threads_per_chain Deprecated. Set the thread count when building
#'   the model, with `stanli_model(threads_per_chain = )`; sampling uses the
#'   count the model was built with. `NULL` (the default) or the model's own
#'   count changes nothing. Any other count still works but gives a warning of
#'   class `deprecatedWarning`, and the model is rebuilt with that count for
#'   this run. Reduction rounding and NUTS draws can differ across thread
#'   counts. Active chains may each use the model's count of threads.
#'   `fit$model$reduce_sum_count` and `reduce_sum_fallbacks` report retained
#'   reductions and graph-lowering refusals (not opaque regions).
#' @param parallel_chains Chains to run at once. Defaults to all of them.
#' @param fixed_param `TRUE` runs Stan's fixed-parameter sampler instead of
#'   NUTS: every chain keeps its parameters at its starting point and only
#'   generated quantities are drawn, which is how a model with no parameters,
#'   or one that simulates data at given values, is run. There is no warmup:
#'   `warmup`, `delta`, `max_depth`, `save_warmup` and `parallel_chains` are
#'   not used, and the chains run one after another. The fit's `sampler`
#'   element then holds only `lp__` and `accept_stat__`, both zero, and its
#'   `report` only the time each chain took.
#' @param refresh Print a progress update every `refresh` transitions within
#'   each phase, plus the first and last transition of the phase. Set to 0 to
#'   suppress the progress lines and the timing and sampler-problem summaries.
#'   The sampler's own notices (a rejected proposal, too few warmup iterations
#'   to adapt) print whatever `refresh` is, as in CmdStan.
#' @param show_messages `FALSE` drops those notices, and with them anything
#'   the model itself prints, during sampling. `TRUE` (the default) shows them.
#'   It does not apply with `fixed_param = TRUE`, which has no sampler notices.
#' @param pars Optional character vector of declared variable names (such as
#'   `"beta"`, selecting all indexed elements of that variable) to keep when
#'   `include = TRUE`, or to drop when
#'   `include = FALSE`. `NULL` (the default) keeps all output columns. Dropped
#'   columns are never allocated in the returned R draws array.
#' @param include Logical scalar. When `TRUE` (the default), keep only the
#'   columns matched by `pars`; when `FALSE`, exclude them.
#' @param metric The metric: `"diag_e"` (the default), `"dense_e"` or
#'   `"unit_e"`, as in CmdStan.
#' @param inv_metric Optional starting inverse metric. For `"diag_e"`, a
#'   numeric vector with one value per unconstrained parameter. For
#'   `"dense_e"`, a symmetric positive definite matrix with one row and column
#'   per unconstrained parameter. A list with one such element per chain gives
#'   each chain its own; a single vector or matrix is used for every chain.
#'   `NULL` starts from the identity. A `"unit_e"` metric takes none. Stan
#'   checks the values and its message is reported when they are not valid.
#'   With adaptation on, the metric is adapted during warmup from this start.
#' @param step_size Optional initial step size, a single positive number used
#'   by every chain. `NULL` uses 1, as CmdStan does. With adaptation on it is
#'   the starting point of the step size search and of dual averaging.
#' @param adapt_engaged `TRUE` adapts the step size and, unless
#'   `metric = "unit_e"`, the metric during warmup. `FALSE` runs no adaptation:
#'   `warmup` iterations are ordinary transitions and `inv_metric` and
#'   `step_size` are used as given. The default, `NULL`, means `TRUE`, so
#'   `warmup = 0` is an error, as in CmdStan and cmdstanr, unless
#'   `adapt_engaged = FALSE`, which then runs at exactly `step_size`.
#' @param adapt_metric `TRUE` (the default) adapts the metric during warmup
#'   when `adapt_engaged` is `TRUE`. `FALSE` adapts only the step size and
#'   keeps `inv_metric` (the identity when `NULL`) as given. It has no effect
#'   with `metric = "unit_e"` or `adapt_engaged = FALSE`.
#' @details Interrupting R (Ctrl-C, or the stop button in RStudio) stops
#'   every chain after its current transition and raises the usual
#'   interrupt; no fit is returned.
#'   An R error raised during the run, such as a time limit from
#'   setTimeLimit(), stops it the same way and is raised again as that error.
#' @return An object of class `stanli_fit`. Its `report` element contains
#'   per-chain warmup and sampling times plus exact divergence and
#'   maximum-treedepth counts. Sampling metadata (`warmup`, `samples`, `thin`, `save_warmup`,
#'   `chains`, and `delta`) records the configuration for downstream conversion;
#'   iteration counts are before thinning.
#'
#'   `metric` is the metric used. `step_size` is a numeric vector with the
#'   step size each chain holds after warmup (the value CmdStan writes as
#'   "Step size"). `inv_metric` is a list with one element per chain holding
#'   the inverse metric after warmup: a numeric vector for `"diag_e"`, an
#'   n x n matrix for `"dense_e"` and `NULL` for `"unit_e"`. Passing `inv_metric = fit$inv_metric`, `step_size =
#'   mean(fit$step_size)` and `adapt_engaged = FALSE` to a later call reuses
#'   an adapted metric and step size. `initial_step_size` is the step size the
#'   chains started from: `step_size` as passed, or 1.
#' @section Numerical stability:
#'   stanli guarantees that the draws have the right distribution, not
#'   that they are the same bit for bit across stanli versions, compilers
#'   or CPUs. Reproducibility with a fixed seed, as described here, holds
#'   within one installation; an upgrade can change every draw. Test fits with \code{\link{stanli_check_fit_ok}()} and compare
#'   posterior means with \code{\link{stanli_check_draws_close}()}, which
#'   allows for Monte Carlo error; tests that compare draws with a stored
#'   snapshot are not supported.
#' @seealso \link{stanli_testing} for the numerical stability contract and
#'   the helpers that downstream tests must use.
#' @export
sample_model <- function(model, chains = 4, seed = NULL, warmup = 1000,
                         samples = 1000, thin = 1, delta = 0.8,
                         max_depth = 10, save_warmup = FALSE, init = NULL,
                         init_radius = 2, pathfinder_init = NULL,
                         parallel_chains = NULL, refresh = 100,
                         threads_per_chain = NULL, fixed_param = FALSE,
                         metric = c("diag_e", "dense_e", "unit_e"),
                         inv_metric = NULL, step_size = NULL,
                         adapt_engaged = NULL, adapt_metric = TRUE,
                         chain_id = 1L, show_messages = TRUE,
                         pars = NULL, include = TRUE) {
  threads_per_chain <- run_threads(model, threads_per_chain, "sample_model")
  seed <- resolve_run_seed(seed)
  chain_id <- check_chain_id(chain_id, chains)
  opts <- list(
    seed = as.integer(seed), chains = check_integer(chains, "chains"),
    warmup = check_integer(warmup, "warmup"),
    samples = check_integer(samples, "samples"),
    thin = check_integer(thin, "thin"),
    delta = check_number(delta, "delta", finite = FALSE),
    max_depth = check_integer(max_depth, "max_depth"),
    save_warmup = isTRUE(save_warmup),
    init_radius = check_number(init_radius, "init_radius", finite = FALSE))
  check_flag(fixed_param, "fixed_param")
  metric <- match.arg(metric)
  if (!is.null(adapt_engaged)) check_flag(adapt_engaged, "adapt_engaged")
  check_flag(adapt_metric, "adapt_metric")
  check_flag(show_messages, "show_messages")
  if (!is.null(step_size))
    check_number(step_size, "step_size", min = 0, strict = TRUE,
                 msg = "step_size must be a single positive finite number")
  if (fixed_param && (metric != "diag_e" || !is.null(inv_metric) ||
                      !is.null(step_size) || isFALSE(adapt_engaged) ||
                      !adapt_metric))
    stop("metric, inv_metric, step_size, adapt_engaged and adapt_metric do ",
         "not apply with fixed_param = TRUE", call. = FALSE)
  # CmdStan, and so cmdstanr, refuses warmup = 0 while adaptation is on,
  # which it is unless the caller turns it off.
  if (is.null(adapt_engaged))
    adapt_engaged <- if (fixed_param) opts$warmup != 0L else TRUE
  if (adapt_engaged && !fixed_param && opts$warmup == 0L)
    stop("The number of warmup samples (num_warmup) must be greater than ",
         "zero if adaptation is enabled.", call. = FALSE)
  if (fixed_param && !is.null(pathfinder_init))
    stop("pathfinder_init does not apply with fixed_param = TRUE",
         call. = FALSE)
  refresh <- check_integer(refresh, "refresh", min = 0L,
                           msg = "refresh must be a single nonnegative integer")
  pathfinder_init <- check_pathfinder_init(init, pathfinder_init)
  load_runtime()
  if (is.null(parallel_chains)) parallel_chains <- max(opts$chains, 1L)
  parallel_chains <- check_integer(parallel_chains, "parallel_chains", min = 1L)
  opts <- c(opts, list(num_threads = parallel_chains, chain_id = chain_id))
  .Call("stanli_r_check_sample_options", opts)
  model <- with_run_seed(model, seed, threads_per_chain)
  col_sel <- select_sample_columns(model, pars, include)
  if (fixed_param)
    return(fixed_param_fit(model, chains, seed, samples, thin, init,
                           init_radius, refresh, chain_id,
                           keep_cols = col_sel$indices,
                           kept_columns = col_sel$columns))
  if (!is.null(pathfinder_init))
    init <- pathfinder_inits(model, seed, chains, pathfinder_init, chain_id)
  init_vec <- algorithm_inits(model, init, chains)
  metric_opts <- metric_options(metric, inv_metric, step_size, adapt_engaged,
                                adapt_metric, as.integer(chains),
                                model$n_unconstrained)
  res <- .Call("stanli_r_sample", model$ptr, opts, init_vec, refresh,
               metric_opts, NULL, show_messages, col_sel$indices)
  algorithm_interrupt(res, "sampling")
  run <- nuts_arrays(res, col_sel$columns)
  nchain <- res$chains
  new_stanli_fit(
    draws = run$draws, sampler = run$sampler, unconstrained = run$unconstrained,
    columns = col_sel$columns, model = model, seed = seed, report = run$report,
    warmup = warmup, samples = samples, thin = max(1, thin), chains = nchain,
    chain_id = chain_id, save_warmup = isTRUE(save_warmup),
    warmup_draws = if (isTRUE(save_warmup)) ceiling(warmup / max(1, thin)) else 0L,
    max_depth = max_depth, delta = as.double(delta),
    metric = metric, step_size = res$step_size,
    initial_step_size = if (is.null(step_size)) 1 else as.double(step_size),
    inv_metric = split_inv_metric(res$inv_metric, metric, nchain,
                                  model$n_unconstrained),
    adapt_engaged = adapt_engaged, adapt_metric = adapt_metric,
    resume = res$resume)
}

# Resolve optional `pars` / `include` column filtering before sampling so
# dropped columns are never allocated in the returned R draws array.
select_sample_columns <- function(model, pars, include) {
  check_flag(include, "include")
  columns <- model$columns
  if (is.null(pars)) {
    if (!include)
      stop("pars must be specified when include = FALSE", call. = FALSE)
    return(list(indices = NULL, columns = columns))
  }
  if (!is.character(pars) || anyNA(pars))
    stop("pars must be a character vector of variable names", call. = FALSE)
  variables <- model_variables(model)
  declared <- unique(variable_base(names(variables)))
  unknown <- setdiff(pars, declared)
  if (length(unknown))
    stop("unknown variable: ", paste(unknown, collapse = ", "), call. = FALSE)
  kept_vars <- if (include) declared[declared %in% pars] else
    declared[!(declared %in% pars)]
  col_vars <- if (length(columns) > 0L) column_variables(variables) else character(0)
  var_bases <- variable_base(col_vars)
  kept <- which(var_bases %in% kept_vars)
  if (length(kept) == length(columns))
    return(list(indices = NULL, columns = columns))
  list(indices = as.integer(kept), columns = columns[kept])
}

# The (draw, chain, variable) arrays and the report of a stanli_r_sample run.
nuts_arrays <- function(res, columns) {
  # C returns (draw, chain, variable) arrays directly so R avoids aperm copies.
  arr <- res$values
  dimnames(arr) <- list(NULL, NULL, columns)
  sc <- .Call("stanli_r_sampler_columns")
  sarr <- res$stats
  dimnames(sarr) <- list(NULL, NULL, sc)
  uarr <- res$unconstrained
  list(draws = arr, sampler = sarr, unconstrained = uarr,
       report = list(warmup_seconds = res$warmup_seconds,
                     sampling_seconds = res$sampling_seconds,
                     n_divergent = res$n_divergent,
                     n_max_treedepth = res$n_max_treedepth))
}

# `a` with the draws of `b` after it, chain by chain. A NULL `a` is no draws.
# The result keeps the chain and variable names of `a`, not its draw names.
append_draws <- function(a, b) {
  if (is.null(a)) return(b)
  na <- dim(a)[1L]
  names <- dimnames(a)
  if (!is.null(names)) names[1L] <- list(NULL)
  out <- array(0, dim = c(na + dim(b)[1L], dim(a)[2L], dim(a)[3L]),
               dimnames = names)
  out[seq_len(na), , ] <- a
  out[na + seq_len(dim(b)[1L]), , ] <- b
  out
}

#' Continue sampling from a fit
#'
#' Runs `samples` more transitions of each chain of a [sample_model()] fit,
#' starting where the chains stopped with their own step size, inverse metric
#' and random stream, and no warmup or adaptation. The result is the fit one
#' call with the summed `samples` would have returned: the same draws, sampler
#' columns and generated quantities, bit for bit.
#'
#' The other settings (seed, thinning, `delta`, `max_depth`, the metric) come
#' from the fit, and the model is the one the fit carries, `fit$model`. A
#' model with different code or data is refused.
#'
#' @param fit A `stanli_fit` from [sample_model()].
#' @param samples Further transitions per chain, before thinning.
#' @param refresh Print a progress update every `refresh` transitions; the
#'   numbering continues from the fit's transitions. 0 prints no progress.
#' @param show_messages `FALSE` drops the sampler's notices and the model's own
#'   output, as in [sample_model()].
#' @param parallel_chains Chains to run at once. Defaults to all of them.
#' @param threads_per_chain Deprecated, as in [sample_model()]: the run uses
#'   the thread count of the fit's model. Another count gives a warning of
#'   class `deprecatedWarning` and rebuilds the model with that count.
#' @param ... Not used; any other sampler setting is an error.
#' @details Interrupting R stops every chain after its current transition and
#'   raises the usual interrupt; no fit is returned.
#'   An R error raised during the run, such as a time limit from
#'   setTimeLimit(), stops it the same way and is raised again as that error.
#' @return A new `stanli_fit` with the new draws, sampler columns and
#'   unconstrained draws appended to the old ones in each chain, after any
#'   saved warmup. `samples` is the total, the `report` sums sampling times and
#'   problem counts, and `seed`, `warmup`, `step_size` and `inv_metric` are
#'   those of `fit`, which is left unchanged.
#' @export
sample_more <- function(fit, samples = 1000, refresh = 100,
                        parallel_chains = NULL, threads_per_chain = NULL,
                        show_messages = TRUE, ...) {
  if (!inherits(fit, "stanli_fit"))
    stop("fit must be a stanli_fit from sample_model()", call. = FALSE)
  extra <- names(list(...))
  if (length(extra) > 0L)
    stop("sample_more() continues the fit's chains with the fit's settings, ",
         "so only samples, refresh, show_messages, parallel_chains and ",
         "threads_per_chain can be given; got ", paste(extra, collapse = ", "), call. = FALSE)
  require_nuts_fit(fit, "sample_more()")
  if (!fit_spec(fit)$resumable)
    stop("this fit has no resume record: sample_nutpie() fits cannot be ",
         "continued", call. = FALSE)
  if (!is.list(fit$resume) || length(fit$resume) != fit$chains)
    stop("this fit has no resume record to continue from; fits made by ",
         "earlier stanli versions carry none", call. = FALSE)
  refresh <- check_integer(refresh, "refresh", min = 0L,
                           msg = "refresh must be a single nonnegative integer")
  check_flag(show_messages, "show_messages")
  model <- fit$model
  threads_per_chain <- run_threads(model, threads_per_chain, "sample_more")
  load_runtime()
  if (is.null(parallel_chains)) parallel_chains <- fit$chains
  parallel_chains <- check_integer(parallel_chains, "parallel_chains", min = 1L)
  opts <- list(
    seed = as.integer(fit$seed),
    chains = as.integer(fit$chains),
    warmup = 0L,
    samples = check_integer(samples, "samples"),
    thin = as.integer(fit$thin),
    delta = as.double(fit$delta),
    max_depth = as.integer(fit$max_depth),
    save_warmup = FALSE,
    init_radius = 2,
    num_threads = as.integer(parallel_chains),
    chain_id = as.integer(fit$chain_id))
  .Call("stanli_r_check_sample_options", opts)
  model <- with_run_seed(model, fit$seed, threads_per_chain)
  metric_opts <- metric_options(
    fit$metric, if (fit$metric == "unit_e") NULL else fit$inv_metric, NULL,
    FALSE, TRUE, as.integer(fit$chains), model$n_unconstrained)
  keep_cols <- if (identical(fit$columns, model$columns)) NULL else {
    idx <- match(fit$columns, model$columns)
    if (anyNA(idx))
      stop("fit columns do not match its model", call. = FALSE)
    as.integer(idx)
  }
  res <- .Call("stanli_r_sample", model$ptr, opts, numeric(0),
               as.integer(refresh), metric_opts, fit$resume, show_messages,
               keep_cols)
  algorithm_interrupt(res, "sampling")
  run <- nuts_arrays(res, fit$columns)
  out <- fit
  out$draws <- append_draws(fit$draws, run$draws)
  out$sampler <- append_draws(fit$sampler, run$sampler)
  out$unconstrained <- append_draws(fit$unconstrained, run$unconstrained)
  out$report$sampling_seconds <- fit$report$sampling_seconds +
    run$report$sampling_seconds
  out$report$n_divergent <- fit$report$n_divergent + run$report$n_divergent
  out$report$n_max_treedepth <- fit$report$n_max_treedepth +
    run$report$n_max_treedepth
  out$samples <- as.integer(fit$samples + samples)
  out$model <- model
  out$resume <- res$resume
  # A fit from as_rfit() carries permutations of its old draw count; make
  # them those of one run with all the draws.
  if (!is.null(out$rfit_permutation))
    out$rfit_permutation <- fit_permutations(out$seed, dim(out$draws)[2L],
                                             length(post_warmup_rows(out)))
  out
}

check_flag <- function(value, name) {
  if (!is.logical(value) || length(value) != 1L || is.na(value))
    stop(name, " must be TRUE or FALSE", call. = FALSE)
  value
}

check_integer <- function(x, name, min = NULL, max = .Machine$integer.max,
                          msg = NULL) {
  lo <- if (is.null(min)) -.Machine$integer.max else min
  if (length(x) != 1L || !is.numeric(x) || is.logical(x) || is.na(x) ||
      !is.finite(x) || x != floor(x) || x < lo || x > max) {
    if (is.null(msg)) {
      msg <- if (!is.null(min)) {
        paste0(name, " must be an integer >= ", min)
      } else {
        paste0(name, " must be an integer")
      }
    }
    stop(msg, call. = FALSE)
  }
  if (max <= .Machine$integer.max) as.integer(x) else as.double(x)
}

check_number <- function(x, name, min = NULL, max = NULL, strict = FALSE,
                         finite = TRUE, msg = NULL) {
  bad <- length(x) != 1L || !is.numeric(x) || is.logical(x) || is.na(x) ||
    (finite && !is.finite(x)) ||
    (!is.null(min) && if (strict) x <= min else x < min) ||
    (!is.null(max) && if (strict) x >= max else x > max)
  if (bad) {
    if (is.null(msg)) {
      msg <- if (!is.null(min) && min == 0 && is.null(max)) {
        paste0(name, " must be a single ",
               if (strict) "positive" else "nonnegative", " number")
      } else {
        paste0(name, " must be a number")
      }
    }
    stop(msg, call. = FALSE)
  }
  as.double(x)
}

check_chain_id <- function(chain_id, chains) {
  msg <- paste("chain_id must be a positive integer, and chain_id + chains - 1",
               "must fit in an integer")
  id <- check_integer(chain_id, "chain_id", min = 1L, msg = msg)
  if (is.numeric(chains) && length(chains) == 1L && is.finite(chains) &&
      as.double(id) + chains - 1 > .Machine$integer.max)
    stop(msg, call. = FALSE)
  id
}

metric_kinds <- c(unit_e = 0L, diag_e = 1L, dense_e = 2L)

metric_length <- function(metric, n) {
  switch(metric, unit_e = 0, diag_e = n, dense_e = n * n)
}

check_inv_metric <- function(x, metric, n) {
  if (!is.numeric(x))
    stop("inv_metric must be numeric", call. = FALSE)
  if (metric == "diag_e") {
    if (length(x) != n || length(dim(x)) > 1L)
      stop("inv_metric for diag_e must be a numeric vector of length ", n,
           call. = FALSE)
  } else if (is.matrix(x) || (n == 1L && length(x) == 1L)) {
    if (length(x) != n * n || (is.matrix(x) && !identical(dim(x), c(n, n))))
      stop("inv_metric for dense_e must be a ", n, " x ", n, " matrix",
           call. = FALSE)
  } else {
    stop("inv_metric for dense_e must be a ", n, " x ", n, " matrix",
         call. = FALSE)
  }
  as.double(x)
}

metric_options <- function(metric, inv_metric, step_size, adapt_engaged,
                           adapt_metric, chains, n) {
  flat <- numeric(0)
  if (!is.null(inv_metric)) {
    if (metric == "unit_e")
      stop("inv_metric cannot be used with metric = \"unit_e\"", call. = FALSE)
    per_chain <- if (is.list(inv_metric)) {
      if (length(inv_metric) != chains)
        stop("an inv_metric list must have one element per chain (", chains,
             ")", call. = FALSE)
      inv_metric
    } else {
      rep(list(inv_metric), chains)
    }
    flat <- unlist(lapply(per_chain, check_inv_metric, metric = metric, n = n),
                   use.names = FALSE)
  }
  list(metric = unname(metric_kinds[metric]),
       inv_metric = flat,
       step_size = if (is.null(step_size)) 1 else as.double(step_size),
       adapt_engaged = isTRUE(adapt_engaged),
       adapt_metric = isTRUE(adapt_metric))
}

split_inv_metric <- function(flat, metric, chains, n) {
  len <- metric_length(metric, n)
  if (len == 0 || length(flat) != chains * len || anyNA(flat))
    return(rep(list(NULL), chains))
  lapply(seq_len(chains), function(chain) {
    x <- flat[(chain - 1) * len + seq_len(len)]
    if (metric == "dense_e") matrix(x, n, n) else x
  })
}

.pathfinder_init_options <- function(x) {
  if (!is.list(x))
    stop("pathfinder_init must be a named list of options", call. = FALSE)
  defaults <- list(num_iterations = 1000L, num_elbo_draws = 25L,
                   history_size = 5L, init_radius = 2)
  if (length(x) > 0L) {
    if (is.null(names(x)) || any(!nzchar(names(x))) || anyDuplicated(names(x)))
      stop("pathfinder_init must be a named list of options", call. = FALSE)
    unknown <- setdiff(names(x), names(defaults))
    if (length(unknown) > 0L)
      stop("unknown pathfinder_init option", if (length(unknown) > 1L) "s" else "",
           ": ", paste(unknown, collapse = ", "), call. = FALSE)
  }
  out <- utils::modifyList(defaults, x)
  for (name in c("num_iterations", "num_elbo_draws", "history_size")) {
    out[[name]] <- check_integer(
      out[[name]], name, min = 1L,
      msg = paste0("pathfinder_init ", name, " must be a positive integer"))
  }
  out$init_radius <- check_number(
    out$init_radius, "init_radius", min = 0,
    msg = "pathfinder_init init_radius must be finite and nonnegative")
  out
}

check_pathfinder_init <- function(init, pathfinder_init) {
  if (is.null(pathfinder_init)) return(NULL)
  if (!is.null(init))
    stop("init and pathfinder_init are mutually exclusive", call. = FALSE)
  .pathfinder_init_options(pathfinder_init)
}

pathfinder_inits <- function(model, seed, chains, options, chain_id) {
  init <- .Call("stanli_r_pathfinder_inits", model$ptr, as.integer(seed),
                as.integer(chains), options, as.integer(chain_id))
  algorithm_interrupt(init, "Pathfinder initialization")
  init
}

#' @export
print.stanli_fit <- function(x, ...) {
  d <- dim(x$draws)
  cat("<stanli fit:", d[2], "chains x", d[1], "draws,", d[3], "columns>\n")
  invisible(x)
}

#' @export
as.array.stanli_fit <- function(x, ...) x$draws

#' Posterior summary
#'
#' Mean, MCSE, sd, quantiles, bulk and tail effective sample size, and
#' rank-normalized split R-hat -- stan's own estimators, so the numbers
#' agree with `stansummary` rather than approximating it.
#'
#' @param object A `stanli_fit`.
#' @param ... Unused.
#' @return A data frame, one row per column.
#' @export
summary.stanli_fit <- function(object, ...) {
  rows <- post_warmup_rows(object)
  draws <- if (length(rows) != dim(object$draws)[1L])
    object$draws[rows, , , drop = FALSE] else object$draws
  d <- dim(draws)
  st <- .Call("stanli_r_summary", draws,
              as.integer(c(d[2], d[1], d[3])))
  m <- t(st)
  out <- data.frame(variable = object$columns, mean = m[, "mean"],
                    mcse_mean = m[, "mcse_mean"], sd = m[, "sd"],
                    mcse_sd = m[, "mcse_sd"], q5 = m[, "q5"],
                    q50 = m[, "q50"], q95 = m[, "q95"],
                    ess_bulk = m[, "ess_bulk"], ess_tail = m[, "ess_tail"],
                    rhat = m[, "r_hat"],
                    stringsAsFactors = FALSE)
  rownames(out) <- NULL
  out
}

#' Convergence diagnostics
#'
#' Divergent transitions, treedepth saturation, E-BFMI, R-hat and
#' bulk/tail effective sample size -- each either confirmed or reported
#' with the number that failed and what to do about it.
#'
#' @param fit A `stanli_fit` from NUTS. The other algorithms have no chains
#'   to diagnose.
#' @return The report, invisibly, after printing it.
#' @export
stanli_diagnose <- function(fit) {
  require_nuts_fit(fit, "stanli_diagnose()")
  rows <- post_warmup_rows(fit)
  slice <- length(rows) != dim(fit$draws)[1L]
  draws <- if (slice) fit$draws[rows, , , drop = FALSE] else fit$draws
  sampler <- if (slice) fit$sampler[rows, , , drop = FALSE] else fit$sampler
  d <- dim(draws)
  txt <- .Call("stanli_r_diagnose", draws, as.integer(c(d[2], d[1], d[3])),
               fit$columns, sampler, as.integer(fit$max_depth))
  cat(txt)
  invisible(txt)
}

#' Find a posterior mode or a penalized maximum likelihood by L-BFGS
#'
#' Runs the L-BFGS optimizer of CmdStan's `optimize` method.
#'
#' With `jacobian = FALSE`, the default (matching CmdStan, cmdstanr and
#' `rstan::optimizing()`), the result is the penalized maximum likelihood:
#' the mode of the density of the constrained parameters, without the
#' change-of-variables Jacobian. With `jacobian = TRUE`, the result is the
#' mode of the posterior density of the unconstrained parameters, which
#' includes the log Jacobian of each change of variables; [laplace_model()]
#' and Pathfinder use this mode. The two results differ for any constrained
#' parameter.
#'
#' The first call with `jacobian = FALSE` compiles the model's log density
#' again without the Jacobian terms, once for each model that has any.
#'
#' @param model A `stanli_model`.
#' @param seed,iter Optimizer configuration. When `seed` is `NULL` (default),
#'   a seed is drawn from R's RNG; an explicit `seed` leaves `.Random.seed`
#'   untouched.
#' @param init Optional start on the unconstrained scale; see
#'   [unconstrain()] to build one from constrained values.
#' @param init_radius Random start radius.
#' @param jacobian `FALSE` (default) for the penalized maximum likelihood,
#'   `TRUE` for the posterior mode of the unconstrained parameters.
#' @return A list with `values` (named), `unconstrained`, `lp` (the log
#'   density at the optimum, with the Jacobian when `jacobian = TRUE`),
#'   `jacobian`, and `seed`.
#' @export
optimize_model <- function(model, seed = NULL, iter = 2000, init = NULL,
                           init_radius = 2, jacobian = FALSE) {
  seed <- resolve_run_seed(seed)
  iter <- check_integer(iter, "iter")
  init_radius <- check_number(init_radius, "init_radius", finite = FALSE)
  jacobian <- check_flag(jacobian, "jacobian")
  load_runtime()
  model <- with_run_seed(model, seed)
  opts <- list(seed = as.integer(seed), iter = iter, jacobian = jacobian,
               init_radius = init_radius)
  if (!is.null(init)) check_unconstrained_init(init)
  init_vec <- if (is.null(init)) numeric(0) else as.double(init)
  r <- .Call("stanli_r_optimize", model$ptr, opts, init_vec)
  algorithm_interrupt(r, "optimization")
  names(r$values) <- model$columns
  r$jacobian <- jacobian
  r$seed <- seed
  r
}
