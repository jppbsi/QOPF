// Experimental host-side indexed queue for GPU OPF profile feasibility.
// No quantum simulation or production classifier is used by this backend.
#include <algorithm>
#include <vector>
#include <cstdint>
#include <limits>
#include <memory>
using u64=std::uint64_t;
using i64=std::int64_t;
struct IndexedHeap {
    std::vector<u64> nodes, position, tickets;
    const std::vector<double>& costs;
    const u64 absent=std::numeric_limits<u64>::max();
    explicit IndexedHeap(const std::vector<double>& c):position(c.size(),std::numeric_limits<u64>::max()),tickets(c.size()),costs(c) { nodes.reserve(c.size()); }
    bool before(u64 a,u64 b) const { return costs[a]!=costs[b]?costs[a]<costs[b]:tickets[a]<tickets[b]; }
    void exchange(u64 a,u64 b) { std::swap(nodes[a],nodes[b]);position[nodes[a]]=a;position[nodes[b]]=b; }
    void update(u64 node,u64 ticket) {
        tickets[node]=ticket;u64 at=position[node];
        if(at==absent) { at=nodes.size();position[node]=at;nodes.push_back(node); }
        while(at && before(nodes[at],nodes[(at-1)/2])) {exchange(at,(at-1)/2);at=(at-1)/2;}
    }
    u64 pop() {
        u64 answer=nodes.front();position[answer]=absent;
        if(nodes.size()==1) {nodes.pop_back();return answer;}
        nodes.front()=nodes.back();nodes.pop_back();position[nodes.front()]=0;u64 at=0;
        while(2*at+1<nodes.size()) {
            u64 child=2*at+1;
            if(child+1<nodes.size() && before(nodes[child+1],nodes[child]))++child;
            if(!before(nodes[child],nodes[at]))break;
            exchange(at,child);at=child;
        }
        return answer;
    }
    bool empty() const {return nodes.empty();}
    std::size_t size() const {return nodes.size();}
};

struct Session {
 std::vector<double> cost;
 std::vector<i64> pred, labels, counts;
 IndexedHeap heap;
 u64 ticket=0;
 Session(u64 n,const i64* truth,const i64* roots,u64 p):cost(n,std::numeric_limits<double>::infinity()),pred(n,-1),labels(n,-1),counts(n,0),heap(cost) {
  for(u64 i=0;i<p;++i) {u64 t=roots[i];cost[t]=0;labels[t]=truth[t];heap.update(t,ticket++);}
 }
};
static std::unique_ptr<Session> state;
extern "C" {
void qp_init(u64 n,const i64* labels,const i64* roots,u64 p) {state=std::make_unique<Session>(n,labels,roots,p);}
i64 qp_source(double* cost) {if(state->heap.empty())return -1;auto s=state->heap.pop();*cost=state->cost[s];return s;}
void qp_updates(i64 source,const i64* targets,const double* values,u64 k) {
 for(u64 i=0;i<k;++i) {u64 t=targets[i];state->cost[t]=values[i];state->pred[t]=source;state->labels[t]=state->labels[source];++state->counts[t];state->heap.update(t,state->ticket++);}
}
const double* qp_costs(){return state->cost.data();}
const i64* qp_pred(){return state->pred.data();}
const i64* qp_labels(){return state->labels.data();}
const i64* qp_counts(){return state->counts.data();}
void qp_destroy(){state.reset();}
}
