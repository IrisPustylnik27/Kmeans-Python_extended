#define PY_SSIZE_T_CLEAN
#define _GNU_SOURCE

#include <Python.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>

void *safe_realloc(void *pointer, size_t new_size);

/*calculating the euclidian distance between two vectors*/
double calc_euclidian_distance(double *vec1, double *vec2, int d);

void assign_vectors_to_clusters(double **pListOfVec, double **pCentroids, int *assignmentsToClusters, int N, int K, int d);

double *update_centroid(double **pListOfVec, int *assignmentsToClusters, int clusterIndex, int N, int d, double *oldCentroid);

void cleanup(double **pListOfVec, double **pCentroids, double *pCentroid, int *assignmentsToClusters, int N, int K, char *pLine, double *pVector);

double **python_list_to_matrix_array(PyObject *pyList, int N, int d);

int *python_list_to_int_array(PyObject *pyList, int k);

PyObject *matrix_array_to_python_list(double **matrix, int N, int d);

double **run_kmeans(double **pListOfVec, double **pCentroids, int *assignmentsToClusters, int N, int K, int d, int iter);

static PyObject *kmeans(PyObject *self, PyObject *args)
{
    int iter;
    int k, N, d;
    PyObject *pyCentroids, *pyListOfVec, *pyAssignmentsToClusters;
    double **pCentroids = NULL, **pListOfVec = NULL;
    int *assignmentsToClusters = NULL;

    if (!PyArg_ParseTuple(args, "OOOiiii", &pyCentroids, &pyListOfVec, &pyAssignmentsToClusters, &N, &k, &d, &iter))
    {
        return NULL;
    }

    if (!PyList_Check(pyCentroids) || !PyList_Check(pyListOfVec) || !PyList_Check(pyAssignmentsToClusters))
    {
        PyErr_SetString(PyExc_TypeError, "Arguments must be lists");
        return NULL;
    }

    pCentroids = python_list_to_matrix_array(pyCentroids, k, d);
    if (pCentroids == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Invalid centroids list");
        cleanup(NULL, pCentroids, NULL, NULL, N, k, NULL, NULL);
        return NULL;
    }

    pListOfVec = python_list_to_matrix_array(pyListOfVec, N, d);
    if (pListOfVec == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Invalid vectors list");
        cleanup(NULL, pCentroids, NULL, NULL, N, k, NULL, NULL);
        return NULL;
    }

    assignmentsToClusters = python_list_to_int_array(pyAssignmentsToClusters, N);
    if (assignmentsToClusters == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Invalid assignments list");
        cleanup(pListOfVec, pCentroids, NULL, NULL, N, k, NULL, NULL);
        return NULL;
    }

    run_kmeans(pListOfVec, pCentroids, assignmentsToClusters, N, k, d, iter);

    PyObject *resultList = matrix_array_to_python_list(pCentroids, k, d);

    cleanup(pListOfVec, pCentroids, NULL, assignmentsToClusters, N, k, NULL, NULL);

    if (resultList == NULL)
    {
        PyErr_SetString(PyExc_ValueError, "Failed to convert result to Python list");
        return NULL;
    }

    return resultList;
}

/*-------------Method table-------------*/

static PyMethodDef kmeansMethods[] = {
    {"kmeans",
     (PyCFunction)kmeans,
     METH_VARARGS,
     PyDoc_STR("kmeans(centroids, vectors, assignments, N, k, d, iter)\n\n"
               "Run k-means clustering algorithm.\n"
               "centroids: list of initial centroids (list of lists)\n"
               "vectors: list of vectors to cluster (list of lists)\n"
               "assignments: list to store assignments of vectors to clusters (list of ints)\n"
               "N: number of vectors\n"
               "k: number of clusters\n"
               "d: dimension of vectors\n"
               "iter: maximum number of iterations")},
    {NULL, NULL, 0, NULL}};

/*-------------Module definition-------------*/

static struct PyModuleDef kmeansmodule = {
    PyModuleDef_HEAD_INIT,
    "kmeansmodule",
    "Python wrapper for k-means",
    -1,
    kmeansMethods};

/*-------------Module initialization-------------*/

PyMODINIT_FUNC PyInit_kmeansmodule(void)
{
    PyObject *m;
    m = PyModule_Create(&kmeansmodule);
    if (!m)
    {
        return NULL;
    }
    return m;
}

double **run_kmeans(double **pListOfVec, double **pCentroids, int *assignmentsToClusters, int N, int K, int d, int iter)
{
    int counter = 0, i = 0;
    const double EPSILON = 0.001;
    double deltaCentroids = 0.0;
    bool isConverged = false;

    /*fun begins*/

    while (counter < iter && !isConverged)
    {
        isConverged = true;
        /* step 1: assign vectors to clusters */
        assign_vectors_to_clusters(pListOfVec, pCentroids, assignmentsToClusters, N, K, d);

        /* step 2: update centroids and calculate the difference */
        for (i = 0; i < K; i++)
        {
            double *oldCentroid = pCentroids[i];
            double *newCentroid = update_centroid(pListOfVec, assignmentsToClusters, i, N, d, oldCentroid);
            deltaCentroids = calc_euclidian_distance(newCentroid, oldCentroid, d);
            if (deltaCentroids >= EPSILON)
            {
                isConverged = false;
            }
            pCentroids[i] = newCentroid;
            cleanup(NULL, NULL, oldCentroid, NULL, 0, 0, NULL, NULL);
        }
        counter++;
    }
    return pCentroids;
}

double **python_list_to_matrix_array(PyObject *pyList, int N, int d)
{

    double **pList = NULL;
    int i, j;

    pList = malloc(N * sizeof(double *));
    if (pList == NULL)
    {
        PyErr_SetString(PyExc_MemoryError, "Memory allocation failed for pList");
        return NULL; // Return NULL if memory allocation fails
    }

    for (i = 0; i < N; i++)
    {
        PyObject *vector = PyList_GetItem(pyList, i);
        pList[i] = malloc(d * sizeof(double));
        if (pList[i] == NULL)
        {
            PyErr_SetString(PyExc_MemoryError, "Memory allocation failed for pList[i]");
            cleanup(pList, NULL, NULL, NULL, i, 0, NULL, NULL);

            return NULL; // Return NULL if memory allocation fails
        }
        for (j = 0; j < d; j++)
        {
            PyObject *item = PyList_GetItem(vector, j);
            pList[i][j] = PyFloat_AsDouble(item);

            if (PyErr_Occurred())
            {
                PyErr_SetString(PyExc_TypeError, "Invalid item in list: expected a float");
                cleanup(pList, NULL, NULL, NULL, i + 1, 0, NULL, NULL);
                return NULL; // Return NULL if conversion fails
            }
        }
    }
    return pList;
}

int *python_list_to_int_array(PyObject *pyList, int k)
{
    int *array = malloc(k * sizeof(int));
    if (array == NULL)
    {
        PyErr_SetString(PyExc_MemoryError, "Memory allocation failed for int array");
        return NULL; // Return NULL if memory allocation fails
    }
    PyObject *item;
    int i;
    for (i = 0; i < k; i++)
    {
        item = PyList_GetItem(pyList, i);
        if (!PyLong_Check(item))
        {
            PyErr_SetString(PyExc_TypeError, "Invalid item in list: expected an integer");
            free(array);
            return NULL; // Return NULL if item is not an integer
        }
        array[i] = (int)PyLong_AsLong(item);
        if (PyErr_Occurred())
        {
            PyErr_SetString(PyExc_TypeError, "Error converting item to integer");
            free(array);
            return NULL; // Return NULL if conversion fails
        }
    }
    return array;
}

void *safe_realloc(void *pointer, size_t new_size)
{
    void *new_pointer = realloc(pointer, new_size);
    if (new_pointer == NULL)
    {
        fprintf(stderr, "An Error Has Occured\n");
        free(pointer);
        exit(1);
        return NULL;
    }
    return new_pointer;
}

double calc_euclidian_distance(double *vec1, double *vec2, int d)
{
    int i;
    double sum = 0.0;
    for (i = 0; i < d; i++)
    {
        sum += (vec1[i] - vec2[i]) * (vec1[i] - vec2[i]);
    }
    return sqrt(sum);
}

void assign_vectors_to_clusters(double **pListOfVec, double **pCentroids, int *assignmentsToClusters, int N, int K, int d)
{
    int i, j;
    for (i = 0; i < N; i++)
    {
        double minDistance = calc_euclidian_distance(pListOfVec[i], pCentroids[0], d);
        int closestCentroid = 0;
        for (j = 1; j < K; j++)
        {
            double distance = calc_euclidian_distance(pListOfVec[i], pCentroids[j], d);
            if (distance < minDistance)
            {
                minDistance = distance;
                closestCentroid = j;
            }
        }
        assignmentsToClusters[i] = closestCentroid;
    }
}

double *update_centroid(double **pListOfVec, int *assignmentsToClusters, int clusterIndex, int N, int d, double *oldCentroid)
{
    int i, j, total = 0;
    double *newCentroid;
    newCentroid = calloc(d, sizeof(double));
    for (i = 0; i < N; i++)
    {
        if (assignmentsToClusters[i] == clusterIndex)
        {
            for (j = 0; j < d; j++)
            {
                newCentroid[j] += pListOfVec[i][j];
            }
            total++;
        }
    }
    if (total == 0)
    {
        for (i = 0; i < d; i++)
        {
            newCentroid[i] = oldCentroid[i];
        }
        return newCentroid;
    }
    for (i = 0; i < d; i++)
    {
        newCentroid[i] = newCentroid[i] / total;
    }
    return newCentroid;
}

void cleanup(double **pListOfVec, double **pCentroids, double *pCentroid, int *assignmentsToClusters, int N, int K, char *pLine, double *pVector)
{
    int i;
    if (pLine != NULL)
    {
        free(pLine);
    }
    if (pVector != NULL)
    {
        free(pVector);
    }
    if (assignmentsToClusters != NULL)
    {
        free(assignmentsToClusters);
    }
    if (pListOfVec != NULL)
    {
        for (i = 0; i < N; i++)
        {
            free(pListOfVec[i]);
        }
        free(pListOfVec);
    }
    if (pCentroids != NULL)
    {
        for (i = 0; i < K; i++)
        {
            free(pCentroids[i]);
        }
        free(pCentroids);
    }
    if (pCentroid != NULL)
    {
        free(pCentroid);
    }
}

PyObject *matrix_array_to_python_list(double **matrix, int N, int d)
{
    int i, j;

    PyObject *outputList = PyList_New(N);
    if (outputList == NULL)
    {
        PyErr_SetString(PyExc_MemoryError, "Memory allocation failed for outputList");
        return NULL; // Return NULL if memory allocation fails
    }

    PyObject *item;
    PyObject *vectorList;

    for (i = 0; i < N; i++)
    {
        vectorList = PyList_New(d);
        if (vectorList == NULL)
        {
            PyErr_SetString(PyExc_MemoryError, "Memory allocation failed for vectorList");
            Py_DECREF(outputList);
            return NULL;
        }
        for (j = 0; j < d; j++)
        {
            item = PyFloat_FromDouble(matrix[i][j]);
            if (item == NULL)
            {
                PyErr_SetString(PyExc_MemoryError, "Memory allocation failed for item");
                Py_DECREF(outputList);
                Py_DECREF(vectorList);
                return NULL;
            }
            PyList_SET_ITEM(vectorList, j, item);
        }
        PyList_SET_ITEM(outputList, i, vectorList);
    }
    return outputList;
}
