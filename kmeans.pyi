def kmeans(
    centroids: list[list[float]],
    vectors: list[list[float]],
    assignments: list[int],
    N: int,
    k: int,
    d: int,
    iter: int
) -> list[list[float]]:
    ...