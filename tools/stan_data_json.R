# Declaration-aware Stan JSON writer, shared by corpus tooling.
# Derived from this repository's gen_brms_models.R (BSD-3-Clause).
decl_ndim <- function(code) {
  lines <- strsplit(code, "\n", fixed = TRUE)[[1]]
  i0 <- grep("^\\s*data\\s*\\{", lines)[1]
  if (is.na(i0)) return(list())
  depth <- 0; out <- list()
  for (i in seq(i0, length(lines))) {
    l <- lines[i]
    depth <- depth + lengths(regmatches(l, gregexpr("{", l, fixed = TRUE))) -
                     lengths(regmatches(l, gregexpr("}", l, fixed = TRUE)))
    if (i > i0 && depth <= 0) break
    l <- sub("//.*$", "", l)
    if (!grepl(";", l)) next
    d <- trimws(sub(";.*$", "", l))
    if (d == "" || grepl("^(data|transformed|parameters|model)", d)) next
    # name is the last identifier before ; (ignoring any = default). Sizes
    # such as [K == 3 ? 4 : 3] hold comparisons, so mask those first.
    d2 <- gsub("[=!<>]=", "  ", d)
    d2 <- sub("=.*$", "", gsub("<[^>]*>", "", d2))
    nm <- regmatches(d2, regexpr("[A-Za-z_][A-Za-z0-9_]*\\s*$", d2))
    if (length(nm) == 0) next
    nm <- trimws(nm)
    ty <- substr(d2, 1, nchar(d2) - nchar(nm))
    n <- 0
    arr <- regmatches(ty, regexpr("^\\s*array\\s*\\[[^]]*\\]", ty))
    if (length(arr) == 1) {
      n <- n + 1 + lengths(regmatches(arr, gregexpr(",", arr, fixed = TRUE)))
      ty <- sub("^\\s*array\\s*\\[[^]]*\\]", "", ty)
    }
    if (grepl("matrix|cov_matrix|corr_matrix|cholesky_factor", ty)) n <- n + 2
    else if (grepl("vector|simplex|ordered|unit_vector", ty)) n <- n + 1
    out[[nm]] <- n
  }
  out
}

num <- function(x) {
  if (is.logical(x)) x <- as.integer(x)
  if (length(x) == 0) return("null")
  if (is.na(x) && !is.nan(x)) return("NaN")          # NA -> NaN token
  if (is.nan(x)) return("NaN")
  if (is.infinite(x)) return(if (x > 0) "Infinity" else "-Infinity")
  if (is.integer(x)) return(format(x, scientific = FALSE, trim = TRUE))
  if (x == round(x) && abs(x) < 1e15)
    return(format(x, digits = 17, scientific = FALSE, trim = TRUE))
  format(x, digits = 17, scientific = TRUE, trim = TRUE)
}

emit <- function(x, ndim) {
  if (is.list(x))
    return(paste0("[", paste(vapply(x, emit, character(1), ndim - 1),
                             collapse = ","), "]"))
  d <- dim(x)
  if (!is.null(d) && length(d) >= 2) {
    # row-major nesting over the leading index
    rows <- lapply(seq_len(d[1]), function(i) {
      slice <- do.call("[", c(list(x, i), rep(list(TRUE), length(d) - 1L),
                             list(drop = FALSE)))
      sub <- array(slice, dim = d[-1])
      emit(sub, length(d) - 1)
    })
    return(paste0("[", paste(unlist(rows), collapse = ","), "]"))
  }
  x <- as.vector(x)
  if (ndim <= 0 && length(x) == 1) return(num(x))
  paste0("[", paste(vapply(x, num, character(1)), collapse = ","), "]")
}

write_json <- function(sd, code, path) {
  nd <- decl_ndim(code)
  # Lists are kept only when the data block declares them (arrays of
  # vectors or matrices).
  keep <- names(sd)[!vapply(names(sd), function(k) {
    v <- sd[[k]]
    is.character(v) || is.factor(v) || (is.list(v) && is.null(nd[[k]]))
  }, logical(1))]
  parts <- vapply(keep, function(k) {
    v <- sd[[k]]
    if (is.list(v)) return(paste0("\"", k, "\":", emit(v, nd[[k]])))
    dd <- dim(v)
    attributes(v) <- NULL
    if (!is.null(dd) && length(dd) >= 2) dim(v) <- dd
    n <- if (!is.null(nd[[k]])) nd[[k]] else
         if (!is.null(dd)) length(dd) else if (length(v) > 1) 1 else 0
    paste0("\"", k, "\":", emit(v, n))
  }, character(1))
  writeLines(paste0("{", paste(parts, collapse = ","), "}"), path)
}

sha256_file <- function(path) {
  if (!file.exists(path)) stop("file does not exist: ", path)
  tool <- if (nzchar(Sys.which("shasum"))) "shasum" else "sha256sum"
  args <- if (tool == "shasum") c("-a", "256", path) else path
  err_file <- tempfile()
  on.exit(unlink(err_file), add = TRUE)
  out <- system2(tool, args, stdout = TRUE, stderr = err_file)
  status <- attr(out, "status")
  if (!is.null(status) && status != 0) {
    err <- if (file.exists(err_file)) readLines(err_file, warn = FALSE) else character(0)
    stop(tool, " failed for ", path, ": ", paste(c(out, err), collapse = "\n"))
  }
  first <- if (length(out) >= 1) trimws(out[1]) else ""
  m <- regmatches(first, regexec("^\\\\?([0-9a-fA-F]{64})([[:space:]]|$)", first))[[1]]
  if (length(m) < 2) {
    err <- if (file.exists(err_file)) readLines(err_file, warn = FALSE) else character(0)
    stop(tool, " produced unexpected output for ", path, ": ",
         paste(c(out, err), collapse = "\n"))
  }
  tolower(m[2])
}

make_checked_reader <- function(root, hashes, pkg_label, subdir = "inst/stan") {
  function(rel) {
    path <- file.path(root, rel)
    if (!file.exists(path)) {
      stop(pkg_label, " has no ", file.path(subdir, rel))
    }
    entry <- hashes[rel]
    if (length(entry) == 0 || is.null(entry[[1]]) || is.na(entry[[1]])) {
      stop("no recorded hash for ", file.path(subdir, rel))
    }
    expected <- as.character(entry[[1]])
    actual <- sha256_file(path)
    if (actual != expected) {
      stop(pkg_label, "'s ", rel, " does not match expected hash\n",
           "  expected sha256 ", expected, "\n  actual   sha256 ", actual)
    }
    readLines(path, warn = FALSE)
  }
}

inline_stan_includes <- function(read_fn, entry, recursive = FALSE) {
  expand <- function(rel, stack) {
    if (rel %in% stack) {
      stop("cyclic #include: ", paste(c(stack, rel), collapse = " -> "))
    }
    out <- character(0)
    for (line in read_fn(rel)) {
      m <- regmatches(line, regexec("^\\s*#include\\s+/?(\\S+)\\s*$", line))[[1]]
      if (length(m) == 2) {
        inc_rel <- m[2]
        if (recursive) {
          out <- c(out, expand(inc_rel, c(stack, rel)))
        } else {
          inc <- read_fn(inc_rel)
          if (any(grepl("^\\s*#include", inc))) {
            stop(inc_rel, " has nested includes")
          }
          out <- c(out, inc)
        }
      } else {
        out <- c(out, line)
      }
    }
    out
  }
  expand(entry, character(0))
}
