from common import configure,STAGE
configure()
import numpy
from setuptools import Extension,setup
setup(name='mouse-exact-pair-probe',ext_modules=[Extension('matrix_gfn2._gfn2_native',[str(STAGE/'runtime_overlay/matrix_gfn2/_gfn2_native.cpp')],include_dirs=[numpy.get_include()],language='c++',define_macros=[('MATRIX_GFN2_NATIVE_LAPACK','1')],extra_compile_args=['-std=c++17','-O3'],extra_link_args=['-framework','Accelerate'])])
