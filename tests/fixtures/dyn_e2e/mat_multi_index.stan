data { int nr_in; int nc_in; array[5] int rs; array[4] int cs; }
parameters { matrix[5, 4] M; }
model {
  int nr = nr_in; int nc = nc_in;
  if (M[1, 1] > 1e9) { nr = 1; nc = 1; }
  target += sum(square(M[rs[1:nr], :]))
          + sum(square(M[:, cs[1:nc]]))
          + sum(square(M[rs[1:nr], cs[1:nc]]));
}
