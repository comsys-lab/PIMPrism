#include "pim_function.h"
#include "def.h"

int main(void)
{
#if TRACE_MODE
    int pim_base[100] = {0, };
    PIM_MANAGER *manager = (PIM_MANAGER*)malloc(sizeof(PIM_MANAGER));
    manager->map_base = pim_base;
    manager->ch_begin = 0;
    manager->ch_end = 1;
    manager->next_idx = 0;
#else
    PIM_MANAGER *manager = PIMregister(1);
    if (!manager) {
        return 0;
    }
#endif

#if PIM_SIM
    SIM_START();
#endif
    for (int i = 0 ; i < 1024 ; i++){
        manager->pim_base[i * 32] = i;
    }

#if PIM_SIM
    SIM_STOP();
#endif

#if TRACE_MODE
    free(manager);
#else
    PIMremove(manager);
#endif
    return 0;
}
