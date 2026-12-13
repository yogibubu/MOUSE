from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();code=Path(__file__).with_name('dense_moment_workspace.hpp').read_text()
s=s.replace('struct IntegralContextNative {',code+'\nstruct IntegralContextNative {\n    DenseMomentWorkspace moment_workspace;\n',1)
marker='''    context->overlap_cholesky.resize(static_cast<std::size_t>(n)*n);''';assert marker in s
s=s.replace(marker,'''    context->moment_workspace.rebuild(n,PyArray_SIZE(context->reference),PyArray_SIZE(context->valence),
        static_cast<const double*>(PyArray_DATA(context->pair_overlap)),
        static_cast<const double*>(PyArray_DATA(context->overlap)),
        static_cast<const double*>(PyArray_DATA(context->pair_dipole)),
        static_cast<const double*>(PyArray_DATA(context->pair_second)),
        static_cast<const double*>(PyArray_DATA(context->centers)),
        static_cast<const std::int64_t*>(PyArray_DATA(context->atom)),
        static_cast<const std::int64_t*>(PyArray_DATA(context->shell)));
'''+marker,1)
a=s.index('    auto* forwarded = PyTuple_Pack(9, density, context->pair_overlap,',s.index('PyObject* context_dense_observables_native'));b=s.index('\n}',a)
s=s[:a]+'''    auto* p=reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(density,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY));
    if(!p)return nullptr;
    if(PyArray_NDIM(p)!=2 || PyArray_DIM(p,0)!=PyArray_DIM(context->core,0)
        || PyArray_DIM(p,1)!=PyArray_DIM(context->core,1)) {
        Py_DECREF(p);PyErr_SetString(PyExc_ValueError,"incompatible cached SCC density");return nullptr;
    }
    auto* result=context->moment_workspace.contract(static_cast<const double*>(PyArray_DATA(p)),
        static_cast<const double*>(PyArray_DATA(context->reference)),
        static_cast<const double*>(PyArray_DATA(context->valence)));
    Py_DECREF(p);return result;'''+s[b:]
a=s.index('    auto* forwarded = PyTuple_Pack(13, context->core, context->overlap,',s.index('PyObject* context_dense_fock_native'));b=s.index('\n}',a)
s=s[:a]+'''    std::array<PyArrayObject*,5> arrays={
        reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(shell_potential,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY)),
        reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(qpot,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY)),
        reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mupot,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY)),
        reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(thetapot,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY)),
        reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(d4,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY))};
    for(auto* a:arrays)if(!a){for(auto* b:arrays)Py_XDECREF(b);return nullptr;}
    const auto atoms=PyArray_SIZE(context->valence);
    if(PyArray_SIZE(arrays[0])!=PyArray_SIZE(context->reference)
        || PyArray_SIZE(arrays[1])!=atoms || PyArray_SIZE(arrays[2])!=3*atoms
        || PyArray_SIZE(arrays[3])!=9*atoms || PyArray_SIZE(arrays[4])!=atoms) {
        for(auto* a:arrays)Py_DECREF(a);
        PyErr_SetString(PyExc_ValueError,"incompatible cached SCC potentials");return nullptr;
    }
    auto* result=context->moment_workspace.assemble(
        static_cast<const double*>(PyArray_DATA(context->core)),
        static_cast<const double*>(PyArray_DATA(context->overlap)),
        static_cast<const double*>(PyArray_DATA(arrays[0])),
        static_cast<const double*>(PyArray_DATA(arrays[1])),
        static_cast<const double*>(PyArray_DATA(arrays[2])),
        static_cast<const double*>(PyArray_DATA(arrays[3])),
        static_cast<const double*>(PyArray_DATA(arrays[4])));
    for(auto* a:arrays)Py_DECREF(a);return result;'''+s[b:]
p.write_text(s)
