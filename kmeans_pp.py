import numpy as np
import kmeansmoudle 
import pandas as pd
import sys

np.random.seed(1234)

class Cluster(object):

    def __init__(self, centroid):
        self.centroid = centroid
        self.points = []

    def update_centroid(self):
        if not self.points:
            return
        total = Vector([0] * len(self.points[0]))
        for point in self.points:
            total += point
        self.centroid = total / len(self.points)

class Vector(object):

    def __init__(self, values, key):
        self.values = values
        self.key = key

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.values, other.values)])

    def __truediv__(self, scalar):
        return Vector([a / scalar for a in self.values])

    def __len__(self):
        return len(self.values)
    
def main():
    d, N, k, maxIter, epsilon= 0, 0, 3, 0, 0
    clusters,assignmentToClusters,vectors , centroids ,initialIndexOfCentroids= [],[],[],[],[]
    file1, file2 = None, None

    # taking args
    if len(sys.argv) < 4 or len(sys.argv) > 7:
        print("An Error Has Occured")
        sys.exit(1)  

    if len(sys.argv) == 6:
        k = int(sys.argv[1])
        maxIter = int(sys.argv[2])
        epsilon = float(sys.argv[3])
        file1 = sys.argv[4]
        file2 = sys.argv[5]

    if len(sys.argv) == 5:
        maxIter = int(sys.argv[1])
        epsilon = float(sys.argv[2])
        file1 = sys.argv[3]
        file2 = sys.argv[4]  

    if maxIter <= 1 or maxIter >= 400:
        print("Incorrect maximum iteration!")
        sys.exit(1)  

    if epsilon <= 0:
        print("Incorrect epsilon!")
        sys.exit(1)

    # read data from file
    df1 = pd.read_csv(file1, header=None)
    df2 = pd.read_csv(file2, header=None)

    joined_df = pd.merge(df1, df2, on=0, how='inner')
    
    for line in joined_df.itertuples(index=False):
        vector = Vector([float(val) for val in line[1:]], line[0])
        vectors.append(vector)
        N += 1
        if d == 0:
            d = len(vector.values)
        if line == "":
            continue

    vectors.sort(key=lambda x: x.key)
    
    if k <= 1 or k >= N:
        print("Incorrect number of clusters!")
        sys.exit(1)
    
    # Initialize first centroid
    centroid = np.random.choice(vectors)
    centroids.append(centroid)
    initialIndexOfCentroids.append(vectors.index(centroid))
    clusters.append(Cluster(centroid))

    # Initialize centroids
    for i in range(1, k):
        probabilities = probability_distribution(vectors, clusters)
        next_centroid_index = np.random.choice(len(vectors), p=probabilities)
        next_centroid = vectors[next_centroid_index]
        centroids.append(next_centroid)
        initialIndexOfCentroids.append(next_centroid_index)
        clusters.append(Cluster(next_centroid))
    
    centroids = kmeansmoudle.run_kmeans(vectors, centroids, assignmentToClusters, N, k, d, maxIter, epsilon)
    
    printCentroids(centroids, initialIndexOfCentroids)

    
def printCentroids(centroids, initialIndexOfCentroids):
    print(",".join(str(index) for index in initialIndexOfCentroids))
    for centroid in centroids:
        print(",".join(f"{value:.4f}" for value in centroid.values))
    

def euclidean_distance(vec1, vec2):
    return sum((a - b) ** 2 for a, b in zip(vec1.values, vec2.values)) ** 0.5

def min_distance_to_centroids(vector, clusters):
    return min(euclidean_distance(vector, cluster.centroid) for cluster in clusters)

def probability_distribution(vectors, clusters):
    distances = np.array([min_distance_to_centroids(vector, clusters) for vector in vectors])
    total_distance = np.sum(distances)
    if total_distance == 0:
        return np.ones(len(vectors)) / len(vectors)
    return distances / total_distance

if __name__ == "__main__":
    main()
    