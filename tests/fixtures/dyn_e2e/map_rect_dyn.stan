functions {
  vector shard_fn(vector phi, vector theta, data array[] real xr, data array[] int xi) {
    int k = xi[1];
    vector[k] sub = theta[1:k];
    return [sum(sub) * phi[1] + xr[1]]';
  }
}
data { int G; array[G, 1] real xr; array[G, 1] int xi; }
parameters { vector[1] phi; array[G] vector[3] theta; }
model {
  vector[G] res = map_rect(shard_fn, phi, theta, xr, xi);
  target += sum(square(res)) + normal_lpdf(phi | 0, 2);
}
