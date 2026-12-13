// Operatori CAMM locali alla geometria: la densità e i potenziali cambiano
// durante SCC, mentre queste combinazioni degli integrali restano costanti.
class DenseMomentWorkspace {
    struct Endpoint {
        npy_intp orbital, atom, shell;
        std::array<double,3> dipole;
        std::array<double,9> second;
        double trace;
    };
    struct Pair { Endpoint left, right; double overlap; };
    std::vector<Pair> pairs_;
    npy_intp size_ = 0, shells_ = 0, atoms_ = 0;
public:
    void rebuild(npy_intp n, npy_intp nshell, npy_intp natom,
        const double* overlap, const double* full_overlap, const double* dipole, const double* second,
        const double* centers, const std::int64_t* atoms,
        const std::int64_t* shells) {
        size_=n; shells_=nshell; atoms_=natom; pairs_.clear();
        npy_intp packed=0;
        for (npy_intp j=0;j<n;++j) for(npy_intp i=0;i<=j;++i,++packed) {
            // Si omettono solo zeri esatti già presenti negli integrali.
            // Una sovrapposizione nulla da sola non basta: i multipoli
            // possono essere non nulli anche per simmetria dell'overlap.
            if (overlap[packed]==0.0 && full_overlap[j*n+i]==0.0
                && std::all_of(dipole+3*packed,dipole+3*packed+3,
                    [](double v){return v==0.0;})
                && std::all_of(second+9*packed,second+9*packed+9,
                    [](double v){return v==0.0;})) continue;
            const auto endpoint=[&](npy_intp orbital) {
                Endpoint e; e.orbital=orbital; e.atom=atoms[orbital];
                e.shell=shells[orbital];
                for(int x=0;x<3;++x)
                    e.dipole[x]=centers[orbital*3+x]*overlap[packed]
                        -dipole[packed*3+x];
                for(int x=0;x<3;++x) for(int y=0;y<3;++y)
                    e.second[x*3+y]=dipole[packed*3+x]*centers[orbital*3+y]
                        +centers[orbital*3+x]*dipole[packed*3+y]
                        -overlap[packed]*centers[orbital*3+x]*centers[orbital*3+y]
                        -second[packed*9+x*3+y];
                e.trace=e.second[0]+e.second[4]+e.second[8];
                return e;
            };
            pairs_.push_back({endpoint(j),endpoint(i),overlap[packed]});
        }
    }
    PyObject* contract(const double* density, const double* reference,
                       const double* valence) const {
        npy_intp sd[1]={shells_},ad[1]={atoms_},md[2]={atoms_,3},td[3]={atoms_,3,3};
        auto* sq=reinterpret_cast<PyArrayObject*>(PyArray_EMPTY(1,sd,NPY_DOUBLE,0));
        auto* aq=reinterpret_cast<PyArrayObject*>(PyArray_EMPTY(1,ad,NPY_DOUBLE,0));
        auto* mu=reinterpret_cast<PyArrayObject*>(PyArray_ZEROS(2,md,NPY_DOUBLE,0));
        auto* theta=reinterpret_cast<PyArrayObject*>(PyArray_ZEROS(3,td,NPY_DOUBLE,0));
        if(!sq||!aq||!mu||!theta) {
            Py_XDECREF(sq);Py_XDECREF(aq);Py_XDECREF(mu);Py_XDECREF(theta);
            return PyErr_NoMemory();
        }
        auto* q=static_cast<double*>(PyArray_DATA(sq));
        auto* a=static_cast<double*>(PyArray_DATA(aq));
        auto* m=static_cast<double*>(PyArray_DATA(mu));
        auto* t=static_cast<double*>(PyArray_DATA(theta));
        std::copy(reference,reference+shells_,q);std::copy(valence,valence+atoms_,a);
        Py_BEGIN_ALLOW_THREADS
        for(const auto& pair:pairs_) {
            const auto accumulate=[&](const Endpoint& e,double value) {
                q[e.shell]-=value*pair.overlap;a[e.atom]-=value*pair.overlap;
                for(int x=0;x<3;++x)m[3*e.atom+x]+=value*e.dipole[x];
                for(int x=0;x<9;++x)t[9*e.atom+x]+=value*e.second[x];
            };
            const auto i=pair.right.orbital,j=pair.left.orbital;
            accumulate(pair.left,density[j*size_+i]);
            if(i!=j)accumulate(pair.right,density[i*size_+j]);
        }
        for(npy_intp atom=0;atom<atoms_;++atom) {
            const double trace=t[9*atom]+t[9*atom+4]+t[9*atom+8];
            for(int x=0;x<3;++x)for(int y=0;y<3;++y)
                t[9*atom+x*3+y]=1.5*t[9*atom+x*3+y]-(x==y?0.5*trace:0.0);
        }
        Py_END_ALLOW_THREADS
        return Py_BuildValue("NNNN",sq,aq,mu,theta);
    }
    PyObject* assemble(const double* core,const double* overlap,
        const double* shell,const double* charge,const double* dipole,
        const double* quadrupole,const double* dispersion) const {
        npy_intp dims[2]={size_,size_};
        auto* result=reinterpret_cast<PyArrayObject*>(PyArray_EMPTY(2,dims,NPY_DOUBLE,0));
        if(!result)return nullptr;
        auto* f=static_cast<double*>(PyArray_DATA(result));
        // Le coppie omesse non hanno correzioni SCC, ma conservano H0.
        for(npy_intp j=0;j<size_;++j)for(npy_intp i=0;i<=j;++i)
            f[j*size_+i]=f[i*size_+j]=core[j*size_+i];
        Py_BEGIN_ALLOW_THREADS
        for(const auto& pair:pairs_) {
            const auto potential=[&](const Endpoint& e) {
                double raw=-charge[e.atom]*pair.overlap,quadratic=0.0;
                for(int x=0;x<3;++x)raw+=dipole[3*e.atom+x]*e.dipole[x];
                for(int x=0;x<9;++x)quadratic+=quadrupole[9*e.atom+x]*e.second[x];
                const double trace=quadrupole[9*e.atom]+quadrupole[9*e.atom+4]
                    +quadrupole[9*e.atom+8];
                return raw+1.5*quadratic-0.5*trace*e.trace;
            };
            const auto& l=pair.left;const auto& r=pair.right;
            const auto index=l.orbital*size_+r.orbital;
            const double left=shell[l.shell]+dispersion[l.atom];
            const double right=shell[r.shell]+dispersion[r.atom];
            const double value=core[index]-0.5*overlap[index]*(left+right)
                +0.5*(potential(l)+potential(r));
            f[index]=value;f[r.orbital*size_+l.orbital]=value;
        }
        Py_END_ALLOW_THREADS
        return reinterpret_cast<PyObject*>(result);
    }
};
