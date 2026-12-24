# Slots of `array[2, 3] tuple(real, array[2] real) g` as nest_tuple_slots()
# holds them: each slot is an array with the draw first.
tuple_slot_fixture <- function(ndraw = 4L) {
  names <- character(0)
  values <- list()
  for (j in 1:3) for (i in 1:2) {
    at <- paste0("g.", i, ".", j)
    names <- c(names, paste0(at, ":1"), paste0(at, ":2"))
    values <- c(values,
                list(array(100 * i + 10 * j + seq_len(ndraw), ndraw)),
                list(array(-(100 * i + 10 * j) - seq_len(2L * ndraw),
                           c(ndraw, 2L))))
  }
  stats::setNames(values, names)
}

test_that("nest_tuple_slots() nests tuple slots whatever order they arrive in", {
  slots <- tuple_slot_fixture()
  ordered <- stanli:::nest_tuple_slots(slots)
  expect_identical(names(ordered), c("1", "2"))
  expect_identical(dim(ordered[["1"]]), c(4L, 2L, 3L))
  expect_identical(dim(ordered[["2"]]), c(4L, 2L, 3L, 2L))
  expect_identical(ordered[["1"]][, 2, 3], 230 + 1:4)
  expect_identical(ordered[["2"]][, 1, 2, ], slots[["g.1.2:2"]])
  set.seed(5)
  for (k in 1:5)
    expect_identical(stanli:::nest_tuple_slots(slots[sample(length(slots))]),
                     ordered)
})

test_that("inits and nest_tuple_slots() fold tuple slots into the same tree", {
  slots <- tuple_slot_fixture(ndraw = 1L)
  # One draw: drop the draw dim to get the values of a constrained init.
  init <- lapply(slots, function(v) if (length(dim(v)) > 1L) v[1L, ] else v[[1L]])
  natural <- stanli:::tuple_init_value(init, natural = TRUE)
  expect_identical(dim(natural), c(2L, 3L))
  nested <- stanli:::nest_tuple_slots(slots)
  for (i in 1:2) for (j in 1:3) {
    expect_identical(natural[[i, j]][["1"]], nested[["1"]][1L, i, j])
    expect_identical(natural[[i, j]][["2"]], nested[["2"]][1L, i, j, ])
  }
  shuffled <- init[rev(seq_along(init))]
  expect_identical(stanli:::tuple_init_value(shuffled, natural = TRUE), natural)
  # The reader form lists the elements first index fastest.
  reader <- stanli:::tuple_init_value(shuffled)
  expect_identical(reader, stanli:::tuple_init_value(init))
  expect_identical(stanli:::variable_groups(
    stats::setNames(rep(list(integer(0)), length(slots)), names(slots))),
    list(g = c(2L, 3L)))
})

test_that("bracket indices give dims and first-index-fastest order", {
  parsed <- stanli:::parse_bracket_indices(c("[2,1]", "[1,2]", "[1,1]", "[2,2]"))
  expect_identical(parsed$dims, c(2L, 2L))
  expect_identical(parsed$order, c(3L, 1L, 2L, 4L))
  expect_identical(stanli:::parse_bracket_indices("[1]")$dims, 1L)
  expect_identical(stanli:::parse_bracket_indices(c("[1,1,1]"))$dims, c(1L, 1L, 1L))
  expect_identical(stanli:::col_major_strides(c(2L, 3L, 4L)), c(1, 2, 6))
})
