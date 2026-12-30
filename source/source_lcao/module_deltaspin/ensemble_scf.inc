// Included after the dense ABACUS BLAS and diagonalization helpers.
namespace ensfe {
using Mat=std::vector<dspin_zvec>;
using Real=std::vector<double>;
using Fields=std::vector<Mat>; // input [k][component][column-major index]
inline double option(const char* name, double d)
{
    const auto p=std::getenv(name);
    return p ? std::stod(p) : d;
}
inline double dot(const Mat& x, const Mat& y, const Real& w)
{
    double r=0;
    for (int k=0; k<w.size(); ++k) r+=w[k]*dspin_dot_herm_flat(x[k],y[k],0);
    return r;
}
inline void axpy(Mat& z, double alpha, const Mat& y)
{
    for (int k=0; k<z.size(); ++k)
        for (int i=0; i<z[k].size(); ++i) z[k][i]+=alpha*y[k][i];
}
inline double norm(const Mat& x, const Real& w) {return std::sqrt(dot(x,x,w));}
inline double distance(Mat x, const Mat& y,const Real& w)
{
    axpy(x,-1,y);
    return norm(x,w);
}
inline double infnorm(const Real& x)
{
    double r=0; for (auto v:x) r=std::max(r,std::abs(v)); return r;
}
inline Real moments(const Mat& d, const Fields& ops)
{
    // ops includes w_k, while D, H and the matrix dual are unweighted.
    Real y(ops.front().size());
    for (int k=0;k<d.size();++k)
        for (int a=0;a<y.size();++a) y[a]+=dspin_dot_herm_flat(d[k],ops[k][a],0);
    return y;
}
inline void add_field(Mat& x, const Fields& ops, const Real& w, const Real& lam)
{
    for (int k=0;k<x.size();++k)
        for (int a=0;a<lam.size();++a)
            for (int i=0;i<x[k].size();++i) x[k][i]+=ops[k][a][i]*(lam[a]/w[k]);
}
inline double error(const Real& x, const Real& target)
{
    Real r=x; for (int i=0;i<x.size();++i) r[i]-=target[i];
    return infnorm(r);
}
inline Real project(Mat& x,const Fields& ops,const Real& w,const Real& b)
{
    Real lam=moments(x,ops);
    const int m=b.size();
    std::vector<Real> l(m,Real(m));
    for (int i=0;i<m;++i)
    {
        lam[i]=b[i]-lam[i];
        for (int j=0;j<=i;++j)
        {
            double c=0;
            for (int k=0;k<w.size();++k) c+=dspin_dot_herm_flat(ops[k][i],ops[k][j],0)/w[k];
            for (int r=0;r<j;++r) c-=l[i][r]*l[j][r];
            // Reject linearly dependent constraints in this test harness.
            if (i==j && !(c>1e-13)) throw std::runtime_error("singular Gram matrix");
            l[i][j]=i==j ? std::sqrt(c): c/l[j][j];
        }
        for (int j=0;j<i;++j) lam[i]-=l[i][j]*lam[j];
        lam[i]/=l[i][i];
    }
    for (int i=m-1;i>=0;--i)
    {
        for (int j=i+1;j<m;++j) lam[i]-=l[j][i]*lam[j];
        lam[i]/=l[i][i];
    }
    add_field(x,ops,w,lam);
    return lam;
}
inline void assemble(dspin_zvec& d, const dspin_zvec& u, const Real& f, int n)
{
    dspin_zvec uf=u;
    for (int j=0;j<n;++j)
        for (int i=0;i<n;++i) uf[i+j*n]*=f[j];
    dspin_gemm_cm('N','C',uf,u,d,n);
    dspin_hsym_flat(d,n);
}
struct Solver
{
    Mat y,l,prev_g,s,prev_d;
    double nu=0,demet=0,ne_err=0;
    int step=0;
    double beta=option("ABA_DASSP_BETA",2.),tau=option("ABA_DASSP_TAU",0.2);
    double cap=option("ENS_CAP",0.6/beta),tol=option("ENS_KKT",1e-6);
    double ctol=option("ENS_SPLIT",1e-6);
    double efermi=0;
    int released=-1;
    double moved_y=0,moved_l=0;
    std::vector<Real> saved_f,init_f;
    int partial=0;
    Real axis,last_lam;
    double removed=0;
    // Optional collinearity symmetry restoration on these particular no-SOC,
    // antiparallel fixtures. Leave H(D) and the entire KKT test unprojected.
    void restore(Mat& blocks,int n)
    {
        const dspin_zc im(0,1);
        const auto nx=axis[0],ny=axis[1],nz=axis[2];
        for (auto& x:blocks)
        for (int j=0;j<n;j+=2)
        for (int i=0;i<n;i+=2)
        {
            const int t=i+j*n;
            const auto avg=0.5*(x[t]+x[t+n+1]);
            const auto spin=0.5*(nz*(x[t]-x[t+n+1])+(nx-im*ny)*x[t+n]+(nx+im*ny)*x[t+1]);
            x[t]=avg+nz*spin; x[t+n+1]=avg-nz*spin;
            x[t+n]=(nx+im*ny)*spin; x[t+1]=(nx-im*ny)*spin;
        }
    }
    // Frozen-spectrum control only. This minimizes over orbits of the
    // initial KS eigenvalues and is not the thermal proximal problem.
    ensemble::OccResult frozen(const Real& w,double ne,double sigma,int type)
    {
        ensemble::OccResult o;
        o.f=init_f; o.nu=0; o.demet=0;
        double count=0;
        for (int k=0;k<w.size();++k) {
            std::reverse(o.f[k].begin(),o.f[k].end());
            for (auto& f:o.f[k]) {
                f=std::max(0.,std::min(1.,f));
                count+=f*w[k];
                // Skip saturated levels whose entropy is negligible to avoid endpoint logarithms.
                if (f<1.e-13 || f>1.-1.e-13) continue;
                double lo=-40,hi=40;
                for (int i=0;i<85;++i) {
                    const double x=(lo+hi)/2;
                    // The filling increases with x, so raise the lower bound for too few electrons and lower the upper bound otherwise.
                    if (dspin_wgauss(x,type)<f) lo=x; else hi=x;
                }
                // Use the entropy matching the chosen smearing so the control energy uses the same convention.
                o.demet+=sigma*w[k]*(type==0 ? -std::exp(-lo*lo)/(2*std::sqrt(std::acos(-1.))) :
                    f*std::log(f)+(1-f)*std::log1p(-f));
            }
        }
        o.ne_error=std::abs(count-ne);
        return o;
    }
    void spectral(Mat& d,const Real& w,int n,double ne,double sigma,int type)
    {
        Mat u(d.size());
        std::vector<Real> a(d.size());
        d=y; axpy(d,1/beta,l);
        for (int k=0;k<w.size();++k) dspin_diag_hermitian_flat(d[k],a[k],u[k],n);
        // Freeze the initial spectrum only for the control run. Otherwise vary all levels at a shared electron count.
        const auto o=std::getenv("ENS_FROZEN") ? frozen(w,ne,sigma,type) : ensemble::solve_occ(a,w,ne,beta,sigma,type,nu);
        nu=o.nu; demet=o.demet; ne_err=o.ne_error;
        saved_f=o.f;
        partial=0;
        for (int k=0;k<w.size();++k) {
            assemble(d[k],u[k],o.f[k],n);
            for (auto f:o.f[k]) partial+=(f>1.e-6 && f<1.-1.e-6);
        }
        // Roundoff in a degenerate spinor eigenspace can seed transverse modes.
        // Apply the requested spin symmetry only on the designated fixtures and measure the correction.
        if (!axis.empty()) {
            auto raw=d;
            restore(d,n);
            removed=distance(raw,d,w);
        }
        prev_d=d;
    }
    double abb(const Mat& g,const Real& w)
    {
        double eta=0.01;
        // Use odd BB1 and even BB2 on the projected, weighted gradient.
        // The first step has no gradient difference, so keep the initial step size until two gradients are available.
        if (!prev_g.empty())
        {
            Mat z=g; axpy(z,-1,prev_g);
            const double sz=std::abs(dot(s,z,w)), ss=dot(s,s,w), zz=dot(z,z,w);
            eta=step%2 ? ss/std::max(1.e-32,sz):sz/std::max(1.e-32,zz);
        }
        prev_g=g;
        return std::min(cap,std::max(1.e-6,eta));
    }
    void verify(const Mat& d, Mat h,const Real& lam,const Fields& ops,
                const Real& b,const Real& w,int n,double ne,double sigma,int type)
    {
        // Diagnostic only. Never feed this conventional KS filling back into the iteration.
        add_field(h,ops,w,lam);
        std::vector<Real> a(w.size());
        Mat u(w.size()),ref(w.size());
        double lo=1e12,hi=-lo;
        for (int k=0;k<w.size();++k) {
            dspin_diag_hermitian_flat(h[k],a[k],u[k],n);
            lo=std::min(lo,a[k].front()-40*sigma); hi=std::max(hi,a[k].back()+40*sigma);
        }
        for (int it=0;it<80;++it) {
            double mid=0.5*(lo+hi),count=0;
            for (int k=0;k<w.size();++k)
                for (auto v:a[k]) count+=w[k]*dspin_wgauss((mid-v)/sigma,type);
            // Raise the trial Fermi level for an electron deficit and lower it for an excess.
            if (count<ne) lo=mid; else hi=mid;
        }
        efermi=0.5*(lo+hi);
        for (int k=0;k<w.size();++k) {
            for (auto& v:a[k]) v=dspin_wgauss((efermi-v)/sigma,type);
            assemble(ref[k],u[k],a[k],n);
        }
        std::ofstream os("verify.tsv",std::ios::app);
        os<<std::setprecision(15)<<step+1<<' '<<nu<<' '<<efermi<<' '<<distance(ref,d,w)
          <<' '<<error(moments(ref,ops),b);
        for (auto v:lam) os<<' '<<v;
        std::ofstream occ("final_occupation.tsv");
        occ<<"k index weight f_first_KS f_spectral f_verified\n";
        for (int k=0;k<w.size();++k)
            for (int i=0;i<n;++i)
                occ<<std::setprecision(16)<<k<<' '<<i<<' '<<w[k]<<' '<<init_f[k][i]<<' '<<saved_f[k][n-1-i]<<' '<<a[k][i]<<'\n';
        os<<'\n';
    }
    struct History {Mat y,l,g,r;};
    std::vector<History> past;
    std::vector<Real> gram;
    // Optional Anderson/DIIS on the joint split state, never on physical occupations.
    // The residual at a state is (G_tan/beta,Y-D). Reapply the same current
    // ABB step to all history columns when combining their images.
    void accelerate(const Mat& d,const Mat& y0,const Mat& g,const Real& w,double eta,int depth)
    {
        // Drop the oldest column when memory is full.
        if (past.size()>=depth)
        {
            past.erase(past.begin()); gram.erase(gram.begin());
            for (auto& row:gram) row.erase(row.begin());
        }
        Mat r=y0; axpy(r,-1,d);
        past.push_back({y0,l,g,std::move(r)});
        const int m=past.size();
        gram.emplace_back();
        for (int i=0;i<m;++i)
        {
            const double q=dot(past[i].g,g,w)/(beta*beta)+dot(past[i].r,past.back().r,w);
            gram[i].push_back(q);
            // Mirror off-diagonal entries only, since the diagonal was already appended above.
            if (i+1<m) gram.back().push_back(q);
        }
        // The newest row was constructed in chronological order.
        std::vector<Real> a(m,Real(m));
        Real c(m,1.);
        for (int i=0;i<m;++i)
        {
            for (int j=0;j<=i;++j)
            {
                double v=gram[i][j];
                // Regularize only the diagonal to stabilize nearly dependent residual histories.
                if (i==j) v+=option("ENS_REG",1e-9)*gram[i][i]+1e-32;
                for (int k=0;k<j;++k) v-=a[i][k]*a[j][k];
                // A nonpositive pivot rules out a real Cholesky factor and makes the DIIS coefficients unreliable.
                if (i==j && !(v>0)) throw std::runtime_error("DIIS factorization");
                a[i][j]=(i==j)?std::sqrt(v):v/a[j][j];
            }
            for (int j=0;j<i;++j) c[i]-=a[i][j]*c[j];
            c[i]/=a[i][i];
        }
        double sum=0;
        for (int i=m-1;i>=0;--i)
        {
            for (int j=i+1;j<m;++j) c[i]-=a[j][i]*c[j];
            c[i]/=a[i][i]; sum+=c[i];
        }
        for (auto& x:c) x/=sum;
        // Keep an unaccelerated step on an ill-conditioned extrapolation.
        if (infnorm(c)>40.) {c.assign(m,0); c.back()=1.;}
        Mat old_l=l;
        for (int i=0;i<m;++i)
        {
            // Use differences with the latest image to reduce loss of precision.
            const auto& p=past[i];
            for (int k=0;k<w.size();++k)
                for (int t=0;t<p.y[k].size();++t)
                {
                    const auto dy=-eta*p.g[k][t];
                    const auto dl=(tau*beta)*(p.r[k][t]+dy);
                    // Initialize each accumulator once at the latest state before adding weighted differences.
                    if (i==0) { y[k][t]=y0[k][t]; l[k][t]=old_l[k][t]; }
                    y[k][t]+=c[i]*((p.y[k][t]-y0[k][t])+dy);
                    l[k][t]+=c[i]*((p.l[k][t]-old_l[k][t])+dl);
                }
        }
        s=y; axpy(s,-1,y0);
    }
    void advance(int outer,Mat& d,Mat& h,const Fields& ops,const Real& b,const Real& w,
                 int n,double ne,double sigma,int type,double drho,const Real& mi,Real dir)
    {
        for (int k=0;k<w.size();++k) for (auto& z:h[k]) z/=w[k];
        ensemble_certified()=false;
        // Prepare the first physical density from a single unmodified KS initialization.
        if (outer==1)
        {
            *this=Solver();
            // Normalize the fixture direction only when explicit spin-axis restoration is requested.
            if (std::getenv("ENS_AXIS")) {
                const double normdir=std::sqrt(dir[0]*dir[0]+dir[1]*dir[1]+dir[2]*dir[2]);
                // Branch: only install an axis when a non-zero target direction exists
                // (e.g. unconstrained first atom in FeO must not divide by zero).
                if (normdir > 1e-12) {
                    for (auto& v:dir) v/=normdir;
                    axis=dir;
                }
            }
            // One extra eigenspectrum at initialization for a frozen-spectrum diagnostic.
            init_f.resize(w.size());
            for (int k=0;k<w.size();++k) {
                dspin_zvec u;
                dspin_diag_hermitian_flat(d[k],init_f[k],u,n);
                std::reverse(init_f[k].begin(),init_f[k].end());
            }
            y=d; last_lam=project(y,ops,w,b);
            l=h;
            for (auto& block:l) for (auto& z:block) z*=-option("ENS_INIT_H",0.);
            std::ofstream os("ensemble.tsv");
            os<<"step scf drho q_dmk q_mi kkt split eta nu ne_error ndiff partial droundtrip demet axis_removed axis_y axis_l use_axis";
            for (int i=0;i<b.size();++i) os<<" m"<<i;
            os<<'\n';
        }
        // Subsequent calls consume the previous spectral density so the gradient uses the rebuilt Hamiltonian.
        else
        {
            // H and drho now refer to the same physical D emitted by the preceding spectral step.
            const double roundtrip=distance(prev_d,d,w);
            Mat g=h; axpy(g,1,l); axpy(g,beta,y); axpy(g,-beta,d);
            Real lam=project(g,ops,w,Real(b.size(),0.));
            last_lam=lam;
            const double eta=abb(g,w),station=norm(g,w);
            const auto m=moments(d,ops);
            const double q=error(m,b),qm=error(mi,b);
            const double ndiff=error(m,mi);
            const Mat y0=y;
            s=g;
            for (auto& block:s) for (auto& z:block) z*=-eta;
            axpy(y,1,s);
            const double split=distance(y,d,w);
            std::ofstream os("ensemble.tsv",std::ios::app);
            os<<std::scientific<<std::setprecision(12)<<step+1<<' '<<outer<<' '<<drho
              <<' '<<q<<' '<<qm<<' '<<station<<' '<<split<<' '<<eta
              <<' '<<nu<<' '<<ne_err<<' '<<ndiff<<' '<<partial<<' '<<roundtrip<<' '<<demet<<' '<<removed<<' '<<moved_y<<' '<<moved_l<<' '<<(!axis.empty());
            for (auto v:mi) os<<' '<<v;
            os<<'\n';
            // Only accept a fully audited frame, with the actual previous density change.
            const bool pass=drho<1e-6 && drho>=0 && q<1e-4 && qm<1e-4 && station<tol
                && split<ctol && ne_err<1e-9 && roundtrip<1e-8 && ndiff<1e-8 && removed<1e-9;
            // Optional continuation: after a tight target, disable both the
            // symmetry restoration and Anderson history for several further steps.
            const int extra=static_cast<int>(option("ENS_RELEASE",0));
            // Release once only after tighter residual checks so the final steps test the unrestricted iteration.
            if (extra>0 && released<0 && station<1.e-8 && split<1.e-8 && q<1.e-7 && drho<1.e-7)
            {
                released=step; axis.clear(); past.clear(); gram.clear();
            }
            const bool done=pass && (extra==0 || (released>=0 && step-released>=extra));
            // Audit the endpoint and selected checkpoints by independent KS filling without changing the next step.
            if (done || outer%200==0 || released==step || (std::getenv("ENS_FROZEN") && (outer==100 || outer==PARAM.inp.scf_nmax-1)))
                verify(d,h,lam,ops,b,w,n,ne,sigma,type);
            // Return before another spectral update to preserve the density that passed the stopping criteria.
            if (done)
            {
                // Do not advance past the verified density. The last verification call
                // deliberately writes it unchanged. Use drho from ensemble.tsv.
                ensemble_certified()=true;
                return;
            }
            const int depth=static_cast<int>(option("ENS_ANDERSON",0));
            // Only activate extrapolation if specifically requested.
            if (released<0 && depth>1 && step>=option("ENS_START",2))
                accelerate(d,y0,g,w,eta,depth);
            // During warm-up, after release or without extrapolation, use the ordinary dual ascent step.
            else {axpy(l,tau*beta,y); axpy(l,-tau*beta,d);}
            ++step;
        }
        removed=moved_y=moved_l=0;
        // Restore both split variables only while the symmetry option is active and record both corrections.
        if (!axis.empty()) {
            Mat raw_y=y, raw_l=l;
            restore(y,n); restore(l,n);
            moved_y=distance(y,raw_y,w); moved_l=distance(l,raw_l,w);
        }
        spectral(d,w,n,ne,sigma,type);
    }
};
} // namespace ensfe
