// Read-only storage probe. Never writes or displays the contents of the input file.
#include <windows.h>
#include <cstdio>
#include <random>
#include <chrono>
int wmain(int argc,wchar_t **argv){
    if(argc!=2) return 1;
    HANDLE f=CreateFileW(argv[1],GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,
                         OPEN_EXISTING,FILE_FLAG_NO_BUFFERING,nullptr);
    LARGE_INTEGER size;
    if(f==INVALID_HANDLE_VALUE || !GetFileSizeEx(f,&size) || size.QuadPart<(1LL<<30)) return 2;
    constexpr DWORD block=4*1024*1024;
    void *buf=VirtualAlloc(nullptr,block,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
    if(!buf) return 3;
    std::mt19937 gen(77);
    for(int mode=0;mode<2;mode++){
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<64;i++){
            LARGE_INTEGER pos;
            pos.QuadPart=(mode ? gen()%(size.QuadPart/block) : i)*block;
            DWORD n=0;
            if(!SetFilePointerEx(f,pos,nullptr,FILE_BEGIN) || !ReadFile(f,buf,block,&n,nullptr) || n!=block) return 4;
        }
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        printf("%s 64 x 4 MiB: %.2f MB/s, %.2f ms/read\n",mode?"Random":"Sequential",64.*block/sec/1e6,sec*1000/64);
    }
    VirtualFree(buf,0,MEM_RELEASE);
    CloseHandle(f);
}
