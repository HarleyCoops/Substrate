#include <stdint.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#if defined(_WIN32) && defined(__x86_64__)
#define ABI __attribute__((sysv_abi))
#else
#define ABI
#endif
extern ABI void mini_schedule(int (*)[3], int, int, int, int);
extern ABI int mini_merge(uint32_t *, int *, int);

int main(void) {
    int plan[256][3];
    for (int n=2; n<=32; n++) for (int a=1; a<n; a++)
    for (int b=a+1; b<=n; b++) for (int passes=1; passes<=5; passes++) {
        int total=n+(passes-1)*(b-a);
        plan[total][0]=-1;
        mini_schedule(plan,n,a,b,passes);
        for (int i=0; i<total; i++) {
            int core=i>=a && i<a+passes*(b-a);
            int pass=core ? (i-a)/(b-a) : 0;
            int p=core ? a+(i-a)%(b-a) : (i<a ? i : i-(total-n));
            assert(plan[i][0]==p && plan[i][1]==(pass ? n+i-b : p) && plan[i][2]==pass);
        }
        assert(plan[total][0]==-1);
    }
    srand(17);
    for (int trial=0; trial<10000; trial++) {
        int n=1+rand()%512, best=-1, r[512], old[512];
        uint32_t len[512];
        for (int i=0; i<n; i++) {
            len[i]=i+1;
            old[i]=r[i]=i==n-1 ? -1 : rand()%9-2;
            if (r[i]>=0 && (best<0 || r[i]<r[best])) best=i;
        }
        assert(mini_merge(len,r,n)==best);
        for (int i=0; i<n-(best>=0); i++) {
            int j=i+(best>=0 && i>best);
            assert(len[i]==(uint32_t)(i==best ? 2*i+3 : j+1));
            assert(r[i]==(i==best ? -1 : old[j]));
        }
    }
    puts("schedule and BPE tests passed");
}
