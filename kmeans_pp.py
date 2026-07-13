import numpy as np
import mykmeanssp
import pandas as pd
import sys

np.random.seed(1234)

class Vector(object):

    def __init__(self, values, key):
        self.values = values
        self.key = key

    def __len__(self):
        return len(self.values)
    
def main():
    d, N, k, maxIter, epsilon= 0, 0, 3, 0, 0
    vectors, centroids, initialIndexOfCentroids = [],[],[]
    file1, file2 = None, None

    # taking args
    if len(sys.argv) < 5 or len(sys.argv) > 6:
        print("An Error Has Occurred")
        sys.exit(1)  
    try: 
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

    except ValueError:
        print("An Error Has Occurred")
        sys.exit(1) 

    if maxIter <= 1 or maxIter >= 400:
        print("Incorrect maximum iteration!")
        sys.exit(1)  

    if epsilon < 0:
        print("Incorrect epsilon!")
        sys.exit(1)
    try: 
        # read data from file
        df1 = pd.read_csv(file1, header=None)
        df2 = pd.read_csv(file2, header=None)

        joined_df = pd.merge(df1, df2, on=0, how='inner')
        joined_df = joined_df.dropna()
    
        for line in joined_df.itertuples(index=False):
            vector = Vector([float(val) for val in line[1:]], int(line[0]))
            vectors.append(vector)
            N += 1
            if d == 0:
                d = len(vector.values)

        vectors.sort(key=lambda x: x.key)
    
        if k <= 1 or k >= N:
            print("Incorrect number of clusters!")
            sys.exit(1)
    
        # Initialize first centroid
        centroid = np.random.choice(vectors)
        centroids.append(centroid)
        initialIndexOfCentroids.append(centroid.key)

        # Initialize centroids
        for i in range(1, k):
            probabilities = probability_distribution(vectors, centroids)
            next_centroid_index = np.random.choice(len(vectors), p=probabilities)
            next_centroid = vectors[next_centroid_index]
            centroids.append(next_centroid)
            initialIndexOfCentroids.append(next_centroid.key)
        
        vectors_values = [vector.values for vector in vectors]
        centroids_values = [centroid.values for centroid in centroids]
    
        centroids = mykmeanssp.fit(centroids_values, vectors_values, N, k, d, maxIter, epsilon)
    
        printCentroids(centroids, initialIndexOfCentroids)
        
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)
    
def printCentroids(centroids, initialIndexOfCentroids):
    print(",".join(str(index) for index in initialIndexOfCentroids))
    for centroid in centroids:
        print(",".join(f"{value:.4f}" for value in centroid))
    

def euclidean_distance(vec1, vec2):
    return sum((a - b) ** 2 for a, b in zip(vec1.values, vec2.values)) ** 0.5

def min_distance_to_centroids(vector, centroids):
    return min(euclidean_distance(vector, centroid) for centroid in centroids)

def probability_distribution(vectors, centroids):
    distances = np.array([min_distance_to_centroids(vector, centroids) for vector in vectors])
    total_distance = np.sum(distances)
    if total_distance == 0:
        return np.ones(len(vectors)) / len(vectors)
    return distances / total_distance

if __name__ == "__main__":
    main()
    