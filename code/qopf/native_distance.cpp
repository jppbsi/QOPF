// Exact X/MCX gate execution using bit-sliced batches of basis labels.
// This accelerates classical simulation only; it does not evaluate distances algebraically.
#include <cstdint>
#include <vector>
extern "C" void qopf_distance_gates(
    uint64_t* basis, int rows, int limbs, int qubits,
    const int* targets, const int* offsets, const int* controls,
    int gates, int inverse) {
    const int lanes=(rows+63)/64;
    std::vector<uint64_t> planes(size_t(qubits)*lanes,0);
    for(int row=0;row<rows;++row)
        for(int q=0;q<qubits;++q)
            if((basis[size_t(row)*limbs+q/64]>>(q%64))&1ULL)
                planes[size_t(q)*lanes+row/64]|=1ULL<<(row%64);
    for(int step=0;step<gates;++step){
        const int g=inverse?gates-1-step:step;
        for(int lane=0;lane<lanes;++lane){
            uint64_t active=~0ULL;
            for(int k=offsets[g];k<offsets[g+1];++k)
                active &= planes[size_t(controls[k])*lanes+lane];
            planes[size_t(targets[g])*lanes+lane]^=active;
        }
    }
    for(int row=0;row<rows;++row){
        for(int limb=0;limb<limbs;++limb)basis[size_t(row)*limbs+limb]=0;
        for(int q=0;q<qubits;++q)
            if((planes[size_t(q)*lanes+row/64]>>(row%64))&1ULL)
                basis[size_t(row)*limbs+q/64]|=1ULL<<(q%64);
    }
}
