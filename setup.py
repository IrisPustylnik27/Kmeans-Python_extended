from setuptools import setup, Extension

module = Extension('kmeansmodule', sources=['kmeansmodule.c'])
setup(
    name='kmeansmodule',
    version='1.0',
    description='K-means clustering module',
    ext_modules=[module]
)