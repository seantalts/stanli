# Exact FNV-1a 64-bit hash over ordered (name, NUL, uint32le arity) entries,
# matching stanli_bridge_schema_id() in r/src/init.c without float precision loss.
fnv1a_bridge_schema_id <- function(names, arities) {
  # 4 x 16-bit little-endian limbs: offset basis 0xcbf29ce484222325.
  limbs <- c(0x2325L, 0x8422L, 0x9ce4L, 0xcbf2L)
  fnv1a_byte <- function(b) {
    limbs[1L] <<- bitwXor(limbs[1L], as.integer(b))
    # Multiply by FNV prime 0x00000100000001b3 = 0x1b3 + (1 << 40), mod 2^64.
    carry <- 0L
    prod <- integer(4L)
    for (i in 1:4) {
      v <- limbs[i] * 0x1b3L + carry
      prod[i] <- bitwAnd(v, 0xffffL)
      carry <- bitwShiftR(v, 16L)
    }
    # Add (limbs << 40): shift left by 2 full limbs + 8 bits.
    sh <- integer(4L)
    sh[3L] <- bitwAnd(bitwShiftL(limbs[1L], 8L), 0xffffL)
    sh[4L] <- bitwAnd(bitwOr(bitwShiftR(limbs[1L], 8L),
                             bitwShiftL(limbs[2L], 8L)), 0xffffL)
    carry <- 0L
    for (i in 1:4) {
      v <- prod[i] + sh[i] + carry
      limbs[i] <<- bitwAnd(v, 0xffffL)
      carry <- bitwShiftR(v, 16L)
    }
  }
  for (idx in seq_along(names)) {
    for (b in as.integer(charToRaw(enc2utf8(names[[idx]])))) fnv1a_byte(b)
    fnv1a_byte(0L)
    a <- as.integer(arities[[idx]])
    for (shift in c(0L, 8L, 16L, 24L))
      fnv1a_byte(bitwAnd(bitwShiftR(a, shift), 0xffL))
  }
  sprintf("%04x%04x%04x%04x", limbs[4L], limbs[3L], limbs[2L], limbs[1L])
}

is_dot_call_head <- function(head) {
  identical(head, as.name(".Call")) ||
    (is.call(head) && length(head) == 3L &&
     identical(head[[1L]], as.name("::")) &&
     identical(head[[2L]], as.name("base")) &&
     identical(head[[3L]], as.name(".Call")))
}

dot_call_arity <- function(expr) {
  args <- as.list(expr)[-c(1L, 2L)]
  if (!length(args)) return(0L)
  nms <- names(args)
  if (!is.null(nms)) {
    # Only PACKAGE is consumed by .Call() itself; COPY, NAOK, and DUP are
    # forwarded as native arguments.
    args <- args[!(nms %in% "PACKAGE")]
  }
  if (any(vapply(args, identical, logical(1), as.name("...")))) return(NA_integer_)
  length(args)
}

# Recursively walk R call/pairlist/expression ASTs without deparsing or regex.
collect_dot_call_sites <- function(expr, context = "") {
  found <- list()
  walk <- function(node) {
    if (is.call(node)) {
      if (is_dot_call_head(node[[1L]]) && length(node) >= 2L) {
        target <- node[[2L]]
        if (is.character(target) && length(target) == 1L && !is.na(target)) {
          found[[length(found) + 1L]] <<- list(
            context = context,
            name = target,
            arity = dot_call_arity(node)
          )
        }
      }
      for (i in seq_along(node)) {
        child <- node[[i]]
        if (!missing(child)) walk(child)
      }
    } else if (is.pairlist(node) || is.expression(node)) {
      for (i in seq_along(node)) {
        child <- node[[i]]
        if (!missing(child)) walk(child)
      }
    }
  }
  walk(expr)
  found
}

namespace_dot_call_sites <- function(ns = asNamespace("stanli")) {
  sites <- list()
  for (obj_name in ls(ns, all.names = TRUE)) {
    f <- get(obj_name, envir = ns)
    if (!is.function(f) || is.primitive(f)) next
    sites <- c(sites,
               collect_dot_call_sites(formals(f), context = obj_name),
               collect_dot_call_sites(body(f), context = obj_name))
  }
  sites
}

test_that("AST walker handles wrapped calls, nested lambdas, and local blocks", {
  f <- function(x) {
    g <- function(y) {
      .Call(
        "nested_routine",
        y,
        x + 1
      )
    }
    local({
      base::.Call("local_routine", PACKAGE = "stanli")
    })
    g(x)
  }
  sites <- collect_dot_call_sites(body(f), context = "f")
  expect_identical(
    sites,
    list(
      list(context = "f", name = "nested_routine", arity = 2L),
      list(context = "f", name = "local_routine", arity = 0L)
    )
  )
})

test_that("dot_call_arity excludes only PACKAGE, not COPY/NAOK/DUP", {
  expect_identical(dot_call_arity(quote(.Call("fn", NAOK = TRUE))), 1L)
  expect_identical(dot_call_arity(quote(.Call("fn", COPY = TRUE, DUP = FALSE))), 2L)
  expect_identical(dot_call_arity(quote(.Call("fn", x, PACKAGE = "stanli"))), 1L)
  expect_identical(dot_call_arity(quote(.Call("fn", NAOK = TRUE, PACKAGE = "stanli"))), 1L)
})

test_that("every .Call in the stanli namespace matches init.c name and arity", {
  registered <- getDLLRegisteredRoutines(getLoadedDLLs()[["stanli"]])$.Call
  reg_arities <- vapply(registered, function(x) as.integer(x$numParameters),
                        integer(1))
  sites <- namespace_dot_call_sites()
  expect_gt(length(sites), 0L)

  problems <- character()
  for (site in sites) {
    if (!(site$name %in% names(reg_arities))) {
      problems <- c(problems, sprintf("%s: unregistered .Call(%s)",
                                      site$context, site$name))
    } else if (is.na(site$arity) || site$arity != reg_arities[[site$name]]) {
      problems <- c(problems, sprintf(
        "%s: .Call(%s) passed %s arg(s), expected %d",
        site$context, site$name, as.character(site$arity),
        reg_arities[[site$name]]))
    }
  }
  expect_identical(problems, character())

  # Reverse check: every registered .Call entry must be referenced in r/R/.
  called <- unique(vapply(sites, function(s) s$name, character(1L)))
  unused <- setdiff(names(reg_arities), called)
  expect_identical(unused, character())
})

test_that("bridge schema hash matches live DLL and r/src/init.c", {
  registered <- getDLLRegisteredRoutines(getLoadedDLLs()[["stanli"]])$.Call
  reg_names <- names(registered)
  reg_arities <- vapply(registered, function(x) as.integer(x$numParameters),
                        integer(1))
  live_hash <- .Call("stanli_bridge_schema_id")
  expect_identical(live_hash, stanli:::bridge_schema_id)
  expect_identical(fnv1a_bridge_schema_id(reg_names, reg_arities), live_hash)

  # When running from the source checkout, verify r/src/init.c directly too.
  init_c <- file.path("..", "..", "src", "init.c")
  if (file.exists(init_c)) {
    text <- paste(readLines(init_c, warn = FALSE), collapse = "\n")
    m <- regmatches(text, regexec(
      "CallEntries\\[\\]\\s*=\\s*\\{(.*?)\\{NULL,\\s*NULL,\\s*0\\}\\s*\\};",
      text))[[1L]]
    expect_length(m, 2L)
    entries <- regmatches(m[[2L]], gregexpr(
      '\\{\\s*"([^"]+)"\\s*,\\s*\\(DL_FUNC\\)\\s*&\\s*[A-Za-z0-9_]+\\s*,\\s*([0-9]+)\\s*\\}',
      m[[2L]], perl = TRUE))[[1L]]
    init_names <- sub('(?s)^\\{\\s*"([^"]+)".*$', "\\1", entries, perl = TRUE)
    init_arities <- as.integer(sub("(?s)^.*,\\s*([0-9]+)\\s*\\}$", "\\1", entries,
                                   perl = TRUE))
    expect_identical(init_names, reg_names)
    expect_identical(unname(reg_arities), init_arities)
    expect_identical(fnv1a_bridge_schema_id(init_names, init_arities),
                     live_hash)
  }
})

test_that("compiled code from another install is reported, not left cryptic", {
  expect_true(stanli:::check_native_routines())
  expect_error(
    stanli:::check_native_routines(schema_id = "0000000000000000"),
    "different installs.*restart R")
  expect_error(
    stanli:::check_native_routines(schema_id = NA_character_),
    "different installs.*got none.*restart R")
})
