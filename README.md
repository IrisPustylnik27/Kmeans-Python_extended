# K-Means++ Clustering with Python and C Extension

This project implements a K-Means clustering program with K-Means++ style centroid initialization.

The project combines Python and C:
Python is used for input processing, data merging, initial centroid selection, and output formatting, while the main K-Means fitting logic is implemented in C and exposed to Python through a custom extension module.

The project was developed as a team project by 2 students.

## Overview

The program receives two input files containing numerical vectors with matching keys.
It merges the files by the first column, sorts the vectors by their keys, selects initial centroids using a probability-based initialization method, and then runs the K-Means algorithm using a C extension module.

The final output includes the indices of the initial centroids and the final centroids after convergence.

## Features

* K-Means clustering with K-Means++ style initialization
* Python frontend with C backend for the clustering computation
* Uses `pandas` to read and merge input files
* Uses `numpy` for probability-based centroid selection
* Uses a fixed random seed for reproducible results
* Supports configurable number of clusters `K`
* Supports configurable maximum number of iterations
* Supports configurable convergence threshold `epsilon`
* Calls a custom C extension module: `mykmeanssp`
* Prints selected initial centroid indices
* Prints final centroids with 4 digits after the decimal point

## Technologies

* Python
* C
* Python C API
* NumPy
* Pandas
* GCC
* Dynamic memory management
* Modular algorithm implementation

## Main Concepts Practiced

* K-Means clustering algorithm
* K-Means++ style centroid initialization
* Euclidean distance calculation
* Probability distribution for centroid selection
* Python and C integration
* Python C extension modules
* Working with NumPy and Pandas
* Data merging and preprocessing
* Manual memory management in C
* Converting Python lists to C arrays and back
* Error handling across Python and C

## Usage

Run the program with:

```bash
python3 kmeans_pp.py [K] max_iter epsilon file1 file2
```

Where:

* `K` is the number of clusters
* `max_iter` is the maximum number of iterations
* `epsilon` is the convergence threshold
* `file1` and `file2` are input files containing vectors
* If `K` is not provided, the default value is `3`

Examples:

```bash
python3 kmeans_pp.py 3 300 0.001 input_1.txt input_2.txt
```

or, using the default value of `K = 3`:

```bash
python3 kmeans_pp.py 300 0.001 input_1.txt input_2.txt
```

## Input Format

Each input file should contain numerical data in CSV format.
The first column is used as a key for joining the two files.

Example `input_1.txt`:

```text
0,1.0,2.0
1,1.5,2.2
2,8.0,9.0
```

Example `input_2.txt`:

```text
0,3.0,4.0
1,3.1,4.2
2,10.0,11.0
```

The program merges the files by the first column, drops missing values, and creates vectors from the remaining numerical columns.

## Output Format

The first output line contains the indices of the initially selected centroids.

The following lines contain the final centroids, one centroid per line.
Each coordinate is printed with 4 digits after the decimal point.

Example:

```text
0,2,1
1.2500,2.1000,3.0500
8.2500,9.1000,10.1500
```

## Algorithm Flow

1. Parse and validate command-line arguments
2. Read two input files using `pandas`
3. Merge the files by the first column
4. Drop missing values
5. Convert each merged row into a vector
6. Sort vectors by their keys
7. Select the first centroid randomly using a fixed seed
8. Select the remaining centroids using a probability distribution based on distance from existing centroids
9. Pass the initial centroids and vectors to the C extension module
10. Run K-Means in C until convergence or until the iteration limit is reached
11. Print the initial centroid indices
12. Print the final centroids

## Python Components

### `Vector`

Represents a vector with:

* `values` — numerical vector coordinates
* `key` — original vector index/key from the input data

### Main Python Functions

* `main` — handles argument parsing, input processing, centroid initialization, and program execution
* `euclidean_distance` — calculates Euclidean distance between two vectors
* `min_distance_to_centroids` — finds the distance from a vector to its closest centroid
* `probability_distribution` — computes probabilities for selecting the next centroid
* `printCentroids` — prints initial centroid indices and final centroids

## C Extension Module

The project uses a custom C extension module named `mykmeanssp`.

The Python code calls:

```python
mykmeanssp.fit(centroids_values, vectors_values, N, k, d, maxIter, epsilon)
```

The C module performs the K-Means fitting process and returns the final centroids back to Python.

The C implementation includes:

* Conversion from Python lists to C matrix arrays
* Conversion from C matrix arrays back to Python lists
* Cluster assignment using Euclidean distance
* Centroid updates
* Convergence checks
* Manual memory allocation and cleanup

## Error Handling

The program validates:

* Number of command-line arguments
* Maximum number of iterations
* Epsilon value
* Number of clusters
* Input file reading and processing

Possible error messages include:

```text
Incorrect number of clusters!
Incorrect maximum iteration!
Incorrect epsilon!
An Error Has Occurred
```

## Team

This project was developed by:

* Ksenia Iaremenko
* Iris Pustylnik

## Notes

This project was created for academic purposes as part of a programming course in TA University.
