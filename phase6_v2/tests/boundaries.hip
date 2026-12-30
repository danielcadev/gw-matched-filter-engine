// Offline boundary test for the real screen, scheduling and selection kernels.
// Supply prescribed FP64 magnitudes in place of the Fourier sum to control ties.
#include "hybrid.hip"
using namespace hybrid;
int main(){
    constexpr int rows=12;
    std::vector<double> y(rows*N);
    std::vector<F32> z(rows*N);
    std::vector<std::vector<int>> expected(rows);
    auto put=[&](int k,int t,double r){y[k*N+t]=r;z[k*N+t]={float(r),0};};
    put(0,8192,4);put(0,24575,4);z[8192].x=std::nextafter(4.f,0.f);expected[0]={8192,24575};
    put(1,8190,7);put(1,8193,6);put(1,24570,6);put(1,24576,7);
    put(2,8220,7);put(2,8322,6);put(2,8424,5);expected[2]={8220,8424};
    put(3,10100,5);put(3,10203,6);put(3,10306,7);expected[3]={10100,10203,10306};
    for(int t=8700;t<8704;t++)put(4,t,5);
    for(int t=9300;t<9305;t++)put(4,t,7);
    expected[4]={8701,9302};
    put(5,9020,7);put(5,9099,7);expected[5]={9099};
    put(6,8999,std::nextafter(4.,0.));put(6,9122,4);put(6,9240,std::nextafter(4.,5.));expected[6]={9122,9240};
    put(7,0,50);put(7,N-1,50);put(7,18000,3.99999);
    put(8,8010,6);put(8,8100,5);put(8,8192,4);expected[8]={8192};
    put(9,10000,5.00000001);put(9,10001,5);expected[9]={10000};
    for(int i=0;i<64;i++){put(10,8192+103*i,4+.01*i);expected[10].push_back(8192+103*i);}
    for(int i=0;i<65;i++)put(11,8192+103*i,5);
    H(hipSetDevice(0));
    Pool p;F32* input;Info* st;int *cnt,*ticks,*overflow,*kept,*ids;Job* jobs;Span* spans;
    Refined* data;Peak* seeds;
    p.alloc(input,z.size(),z.data());p.alloc(st,1);p.alloc(cnt,rows);p.alloc(ticks,rows*cap);
    p.alloc(overflow,rows);p.alloc(kept,rows);p.alloc(ids,rows*capacity);p.alloc(jobs,rows*cap);
    p.alloc(spans,rows);p.alloc(data,rows*cap);p.alloc(seeds,rows*capacity);
    H(hipMemset(st,0,sizeof(Info)));H(hipMemset(cnt,0,rows*sizeof(int)));
    screen<<<dim3(N/256,rows),256>>>(input,0,cnt,ticks,st,true);
    schedule<<<rows,cap>>>(cnt,ticks,jobs,spans,overflow,st,cap);
    H(hipGetLastError());
    Info report;int dense;
    H(hipMemcpy(&report,st,sizeof(Info),hipMemcpyDeviceToHost));
    H(hipMemcpy(&dense,overflow,sizeof(int),hipMemcpyDeviceToHost));
    assert(report.dense==1 && dense==11);
    std::vector<Job> tasks(report.jobs);
    std::vector<Refined> ref;
    H(hipMemcpy(tasks.data(),jobs,report.jobs*sizeof(Job),hipMemcpyDeviceToHost));
    for(auto j:tasks){double r=y[j.k*N+(j.t&65535)];ref.push_back({{r,0},r,0,r});}
    H(hipMemcpy(data,ref.data(),ref.size()*sizeof(Refined),hipMemcpyHostToDevice));
    choose<<<rows,32>>>(jobs,spans,data,kept,seeds,ids,st);
    H(hipGetLastError());
    int n[rows];Peak out[rows*capacity];
    H(hipMemcpy(n,kept,sizeof(n),hipMemcpyDeviceToHost));
    H(hipMemcpy(out,seeds,sizeof(out),hipMemcpyDeviceToHost));
    H(hipMemcpy(&report,st,sizeof(report),hipMemcpyDeviceToHost));
    for(int k=0;k<rows;k++){
        assert(n[k]==int(expected[k].size()));
        for(int i=0;i<n[k];i++)assert(expected[k][i]==out[k*capacity+i].tick);
    }
    assert(report.status.ties==1 && report.status.plateaus==2 && !report.status.bad);
    puts("PASS: 12 rows, guarded threshold, FP64 near tie, distance, masks, plateaus, tie, 64 and 65 candidates.");
}
