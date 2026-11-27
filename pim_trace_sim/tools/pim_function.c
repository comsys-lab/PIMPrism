#include "pim_function.h"
#if TRACE_MODE
#include "AiM_trace.h"
#else
#include "AiM_asm.h"
#endif

volatile int *map_pim(void **out_map_base, size_t *out_map_size)
{
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        perror("open /dev/mem");
        return NULL;
    }

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        perror("sysconf(_SC_PAGESIZE)");
        close(fd);
        return NULL;
    }

    off_t page_base   = PIM_BASE_ADDR & ~((off_t)page_size - 1);
    off_t page_offset = PIM_BASE_ADDR - page_base;
    size_t map_size   = (size_t)PIM_SIZE + (size_t)page_offset;

    void *map = mmap(NULL, map_size,
                     PROT_READ | PROT_WRITE,
                     MAP_SHARED,
                     fd, page_base);
    if (map == MAP_FAILED) {
        perror("mmap");
        close(fd);
        return NULL;
    }

    close(fd);

    if (out_map_base)
        *out_map_base = map;
    if (out_map_size)
        *out_map_size = map_size;

    volatile int *pim = (volatile int *)((uint8_t *)map + page_offset);
    return pim;
}

PIM_MANAGER* PIMregister(int n_ch)
{
    PIM_MANAGER* manager = (PIM_MANAGER*)malloc(sizeof(PIM_MANAGER));
    if (manager == NULL) {
        return NULL; 
    }
    manager->map_base = NULL;
    manager->map_size = 0;

    manager->pim_base = (uint16_t *)map_pim(&manager->map_base, &manager->map_size);
    if (!manager->pim_base) {
        return NULL;
    }

    manager->ch_begin = 0;
    manager->ch_end = n_ch;
    manager->next_idx = 0;
    
    return manager;
}

void PIMremove(PIM_MANAGER* manager)
{
    munmap(manager->map_base, manager->map_size);
    free(manager);
}

/* write one column access worth of host elements.  elem_idx is the
 * index of the first element in hostData.  The element width comes from the device
 * configuration file, so this is the only place that knows how many stores a column
 * access takes and how wide each store is. */
/* write a run of host elements into one column access.  This is a
 * macro, not a function, so that a 16-bit build expands to exactly the statements
 * these call sites had before and produces the same code as before.  The element
 * width comes from the device configuration file. */
#if ELEMENT_BITS_ == 16
#define STORE_RUN(mgr, addr_, src, base_idx, n)                                      \
    do {                                                                             \
        for (int offset = 0; offset < (n); offset++) {                               \
            uint64_t byte_offset = (addr_) + offset * sizeof(uint16_t);              \
            volatile uint16_t *p = (volatile uint16_t *)((volatile uint8_t *)(mgr)->pim_base + byte_offset); \
            *p = (src)[(base_idx) + offset];                                         \
        }                                                                            \
    } while (0)
#else
/* One byte carries ELEMS_PER_STORE elements, so a run is written byte by byte.  A run
 * that is not a whole number of bytes would need the byte read first; the kernels
 * here always pass a run whose bytes come out whole. */
#define STORE_RUN(mgr, addr_, src, base_idx, n)                                      \
    do {                                                                             \
        volatile uint8_t *sr_base = (volatile uint8_t *)(mgr)->pim_base;             \
        long sr_src = RUN_BYTES(base_idx);                                           \
        for (long k = 0; k < RUN_BYTES(n); k++) {                                    \
            sr_base[(addr_) + k] = ((const uint8_t *)(src))[sr_src + k];             \
        }                                                                            \
    } while (0)
#endif

PIM_BUFFER* PIMmalloc(PIM_MANAGER* manager, int size, int mode)
{
    PIM_BUFFER *buffer = (PIM_BUFFER *)malloc(sizeof(PIM_BUFFER));
    if (!buffer) {
        perror("malloc PIM_BUFFER");
        return NULL;
    }

    int n_bank;
    int n_ch = manager->ch_end - manager->ch_begin;
    switch(mode){
        case 0: n_bank=n_ch*NUM_BGS*NUM_BANKS; break;
        case 1: n_bank=n_ch*NUM_BGS; break;
        case 2: n_bank=n_ch; break;
        default: return NULL;
    }
    int size_per_bank = size / n_bank;

    buffer->size = size;
    buffer->size_per_bank = size_per_bank;
    buffer->row_idx = manager->next_idx;
    buffer->mode = mode;

    if(size_per_bank == 0){
        printf("[Error] PIMmalloc: dimension too small! (size %d over %d banks)\n",
               size, n_bank);
        free(buffer);
        return NULL;
    }

    /* Round up: a buffer whose per-bank slice is shorter than a row still
     * occupies one row. Truncating here reported failure for any buffer with
     * size_per_bank < ROW_SIZE (e.g. 04_Decoder's pim_Q: 4096 / 16ch = 256). */
    int needed_rows = (size_per_bank + ROW_SIZE - 1) / ROW_SIZE;
    manager->next_idx += needed_rows;
#if SCALE_BITS_ && !SCALE_IN_ACCESS_ && SCALE_PLACEMENT_ == 3
    /* Keep the scale rows inside this buffer's allocation, after its elements. */
    int element_accesses = (size_per_bank + WORD_SIZE - 1) / WORD_SIZE;
    int scale_accesses = (element_accesses + MAC_PER_SCALE_ACCESS - 1)
                         / MAC_PER_SCALE_ACCESS;
    manager->next_idx += (scale_accesses + NUM_COLS - 1) / NUM_COLS;
#endif

    return buffer;
}

void PIMfree(PIM_BUFFER *pimbf)
{
    if(pimbf) free(pimbf);
}

int PIMmemcpy(PIM_MANAGER *manager, PIM_BUFFER *pimbf, uint16_t *hostData, int host_data_size){
    if(host_data_size != pimbf->size){
        printf("[Error] PIMmemcpy: dimension mismatch!\n");
        return 0;
    }

    // Mode 0: All Banks (CH -> BG -> BK)
    if(pimbf->mode == 0){
        for(int ch = manager->ch_begin; ch < manager->ch_end; ch++){
            for(int bg = 0; bg < NUM_BGS; bg++){
                for(int bk = 0; bk < NUM_BANKS; bk++){
                    int idx = (ch * NUM_BGS + bg) * NUM_BANKS + bk;
                    idx *= pimbf->size_per_bank;

                    for(int i = 0; i < (pimbf->size_per_bank / WORD_SIZE); i++){
                        int row = i / ELEM_COLS + pimbf->row_idx;
                        int col = i % ELEM_COLS;

                        uint64_t addr = addr_gen(ch, 0, bg, bk, row, col);

#if TRACE_MODE
                        printf("Addr ch: %d, bg: %d, bk: %d, row: %d, col: %d\n", ch, bg, bk, row, col);
#else
                        STORE_RUN(manager, addr, hostData, idx + i * WORD_SIZE, WORD_SIZE);
#endif
                    }
                }
            }
        }
    }

    // Mode 1: Bank 0 of each BG (CH -> BG, BK fixed to 0)
    else if(pimbf->mode == 1){
        for(int ch = manager->ch_begin; ch < manager->ch_end; ch++){
            for(int bg = 0; bg < NUM_BGS; bg++){
                int bk = 0; 
                
                int idx = (ch * NUM_BGS + bg); 
                idx *= pimbf->size_per_bank;

                for(int i = 0; i < (pimbf->size_per_bank / WORD_SIZE); i++){
                    int row = i / ELEM_COLS + pimbf->row_idx;
                    int col = i % ELEM_COLS;

                    uint64_t addr = addr_gen(ch, 0, bg, bk, row, col);

#if TRACE_MODE
                    printf("Addr ch: %d, bg: %d, bk: %d, row: %d, col: %d\n", ch, bg, bk, row, col);
#else
                    STORE_RUN(manager, addr, hostData, idx + i * WORD_SIZE, WORD_SIZE);
#endif
                }
            }
        }
    }

    // Mode 2: Bank 0 of BG 0 only (CH only, BG=0, BK=0)
    else if(pimbf->mode == 2){
        for(int ch = manager->ch_begin; ch < manager->ch_end; ch++){
            int idx = ch * pimbf->size_per_bank;

            for(int i = 0; i < (pimbf->size_per_bank / WORD_SIZE); i++){
                int row = i / ELEM_COLS + pimbf->row_idx;
                int col = i % ELEM_COLS;

                uint64_t addr = addr_gen(ch, 0, 0, 0, row, col);
#if TRACE_MODE
                printf("Addr ch: %d, bg: %d, bk: %d, row: %d, col: %d\n", ch, 0, 0, row, col);
#else
                STORE_RUN(manager, addr, hostData, idx + i * WORD_SIZE, WORD_SIZE);
#endif
            }
        }
    }

    else{
        return 0;
    }
    return 1;
}

/* columns: how many element columns of the row the following compute commands
 * actually read.  MAC reads global-buffer column c for weight column c, so the
 * vector has to sit at the start of the row and only the columns it spans need
 * moving; copying the whole row moves padding no MAC command reads. */
static inline void load_input_to_pim(PIM_MANAGER *manager, int row_addr, int columns) {
    for (int col = 0; col < columns; col++) {
        for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
            aim_copy_bkgb((void *)manager->pim_base, addr_gen(ch, 0, 0, 0, row_addr, col));
        }
    }

#if SCALE_BITS_ && !SCALE_IN_ACCESS_
    /* the elements just moved into the global buffer carry block
     * scales of their own, and they have to be there too.  The row holds
     * NUM_COLS * WORD_SIZE elements, which is that many divided by the block size
     * blocks, and one column access carries SCALES_PER_ACCESS of those scales.
     *
     * Two places they can come from.  Reading them out of a bank costs a column
     * access each, the same as the weight side.  Having the host write them into the
     * global buffer costs a write to that buffer and no bank access at all, which is
     * placement option 4. */
    {
        const int scale_accesses =
            (columns * WORD_SIZE / BLOCK_SIZE_ + SCALES_PER_ACCESS - 1)
            / SCALES_PER_ACCESS;
        for (int i = 0; i < scale_accesses; i++) {
            for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
#if ACTIVATION_SCALE_FROM_HOST_
                aim_wr_gb((void *)manager->pim_base,
                          addr_gen(ch, 0, 0, 0, row_addr, i));
#else
                aim_copy_bkgb((void *)manager->pim_base,
                              addr_gen(ch, 0, 0, 0, row_addr, i));
#endif
            }
        }
    }
#endif
}

static inline void execute_pim_mac(PIM_MANAGER *manager, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_mac_abk((void *)manager->pim_base, addr_gen(ch, 0, 0, 0, row_addr, col_addr));
    }
}

#if SCALE_BITS_
/* Bring one column of block scales into the global buffer.  Placement 2 keeps these
 * columns after the element columns in the same row. */
static inline void load_scale_to_pim(PIM_MANAGER *manager, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_copy_bkgb((void *)manager->pim_base, addr_gen(ch, 0, 0, 0, row_addr, col_addr));
    }
}
#endif

static inline void read_pim_result(PIM_MANAGER *manager, uint16_t *output, int output_base_idx) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        uint16_t mac_result = aim_rd_mac((void *)manager->pim_base, addr_gen(ch, 0, 0, 0, 0, 0));
        output[output_base_idx + ch] = *(uint16_t *)&mac_result; 
    }
}

int PIMgemv(PIM_MANAGER *manager, PIM_BUFFER *input, PIM_BUFFER *weight, uint16_t *output, 
            int b, int in_h, int w_h, int w_r, int w_c)
{
    // 1. Dimension Checks
    if (input->size != b * in_h * w_r) {
        printf("[Error] PIMgemv: input dimension mismatch! (Expected: %d, Actual: %d)\n", b * in_h * w_r, input->size);
        return 0;
    }
    if (weight->size != b * w_h * w_r * w_c) {
        printf("[Error] PIMgemv: weight dimension mismatch! (Expected: %d, Actual: %d)\n", b * w_h * w_r * w_c, weight->size);
        return 0;
    }

    int h_ratio = (w_h > 0) ? (in_h / w_h) : 0;
    if (h_ratio == 0) {
        printf("[Error] PIMgemv: # heads of input is smaller than weight or div by zero!\n");
        return 0;
    }

    int n_ch = manager->ch_end - manager->ch_begin;
    int n_bank = n_ch * NUM_BGS * NUM_BANKS;
    int c_per_bank = w_h * w_c / n_bank;

    if (c_per_bank == 0) {
        printf("[Error] PIMgemv: weight dimension error (c_per_bank is 0)!\n");
        return 0;
    }

    // 2. Pre-calculation for Loops
#if SCALE_BITS_ && !SCALE_IN_ACCESS_ && SCALE_PLACEMENT_ == 3
    /* Scale rows follow the weight's element rows inside its allocation. */
    const int scale_row = weight->row_idx
                        + (weight->size_per_bank + ROW_SIZE - 1) / ROW_SIZE;
#endif
    const int num_iters = weight->size_per_bank / (b * WORD_SIZE); 
    
    // Case A: Small Vector (w_r <= ROW_SIZE)
    if (w_r <= ROW_SIZE) {
        int vec_chunk_size = w_r / WORD_SIZE;
        int load_interval = vec_chunk_size * c_per_bank;

        /* In Case A a whole input vector fits inside one row, so several
         * (idx_b, idx_h) groups share a row. The row that holds a group's
         * vector is therefore derived from the group index - a free-running
         * counter would walk past the rows PIMmalloc actually reserved
         * (size_per_bank / ROW_SIZE of them) and read the next buffer. */
        const int vecs_per_row = ROW_SIZE / w_r;
        const int input_rows = (input->size_per_bank + ROW_SIZE - 1) / ROW_SIZE;

        for (int idx_b = 0; idx_b < b; idx_b++) {            
            for (int idx_h = 0; idx_h < h_ratio; idx_h++) {
                int idx_in = (idx_b * h_ratio + idx_h) / vecs_per_row;
                if (idx_in >= input_rows) {
                    idx_in = input_rows - 1;
                }

                for (int idx_w = 0; idx_w < num_iters; idx_w++) {
                    
                    // Step 1: Input Loading
                    if (idx_w % load_interval == 0) {
                        /* Narrowing the copy to the columns the MAC commands
                         * read changes the command stream of every Case A
                         * kernel whose vector is shorter than a row, so the
                         * measurement that wants it asks for it. */
#if defined(C_INPUT_COPY_SPAN) && C_INPUT_COPY_SPAN
                        load_input_to_pim(manager, input->row_idx + idx_in,
                                          vec_chunk_size);
#else
                        load_input_to_pim(manager, input->row_idx + idx_in,
                                          ELEM_COLS);
#endif
                    }

                    // Step 2: MAC Execution
                    int base_offset = idx_b * num_iters;
                    int weight_row_offset = (base_offset + idx_w) / ELEM_COLS;
                    int weight_col = (base_offset + idx_w) % ELEM_COLS;

#if SCALE_BITS_ && !SCALE_IN_ACCESS_
                    /* One scale column covers MAC_PER_SCALE_ACCESS compute commands.
                     * A format whose scale rides in the element access needs none of
                     * this (placement option 1).  Placement 3 puts the
                     * scales in a row of their own, so the fetch lands on a different
                     * row and the device has to open it. */
#if SCALE_PLACEMENT_ == 3
                    int scale_idx = (base_offset + idx_w) / MAC_PER_SCALE_ACCESS;
                    if (idx_w == 0 || (base_offset + idx_w) % MAC_PER_SCALE_ACCESS == 0) {
                        load_scale_to_pim(manager, scale_row + scale_idx / NUM_COLS,
                                          scale_idx % NUM_COLS);
                    }
#else
                    if (idx_w == 0 || weight_col % MAC_PER_SCALE_ACCESS == 0) {
                        int scale_col = ELEM_COLS + weight_col / MAC_PER_SCALE_ACCESS;
                        load_scale_to_pim(manager, weight->row_idx + weight_row_offset, scale_col);
                    }
#endif
#endif
                    execute_pim_mac(manager, weight->row_idx + weight_row_offset, weight_col);

                    // Step 3: Read Result
                    if (idx_w % vec_chunk_size == (vec_chunk_size - 1)) {
                        int out_base_idx = (idx_w / w_r) * n_ch;
                        read_pim_result(manager, output, out_base_idx);
                    }
                }
            }
        }
    }
    // Case B: Large Vector (w_r > ROW_SIZE)
    else {
        int chunks_per_row = w_r / ROW_SIZE;
        int vec_chunk_limit = w_r / WORD_SIZE;

        for (int idx_b = 0; idx_b < b; idx_b++) {
            for (int idx_h = 0; idx_h < h_ratio; idx_h++) {
                int idx_in = 0;

                for (int idx_w = 0; idx_w < num_iters; idx_w++) {
                    
                    // Step 1: Input Loading
                    if (idx_w % ELEM_COLS == 0) {
                        int row_offset = idx_in + (chunks_per_row * idx_h) + (chunks_per_row * h_ratio * idx_b);
                        load_input_to_pim(manager, input->row_idx + row_offset,
                                          ELEM_COLS);
                        idx_in++;
                    }

                    // Step 2: MAC Execution
                    int base_offset = idx_b * num_iters;
                    int weight_row_offset = (base_offset + idx_w) / ELEM_COLS;
                    int weight_col = (base_offset + idx_w) % ELEM_COLS;

#if SCALE_BITS_ && !SCALE_IN_ACCESS_
                    /* One scale column covers MAC_PER_SCALE_ACCESS compute commands.
                     * A format whose scale rides in the element access needs none of
                     * this (placement option 1).  Placement 3 puts the
                     * scales in a row of their own, so the fetch lands on a different
                     * row and the device has to open it. */
#if SCALE_PLACEMENT_ == 3
                    int scale_idx = (base_offset + idx_w) / MAC_PER_SCALE_ACCESS;
                    if (idx_w == 0 || (base_offset + idx_w) % MAC_PER_SCALE_ACCESS == 0) {
                        load_scale_to_pim(manager, scale_row + scale_idx / NUM_COLS,
                                          scale_idx % NUM_COLS);
                    }
#else
                    if (idx_w == 0 || weight_col % MAC_PER_SCALE_ACCESS == 0) {
                        int scale_col = ELEM_COLS + weight_col / MAC_PER_SCALE_ACCESS;
                        load_scale_to_pim(manager, weight->row_idx + weight_row_offset, scale_col);
                    }
#endif
#endif
                    execute_pim_mac(manager, weight->row_idx + weight_row_offset, weight_col);

                    // Step 3: Read Result
                    if (idx_w % vec_chunk_limit == (vec_chunk_limit - 1)) {
                        int out_base_idx = (idx_w / w_r) * n_ch;
                        read_pim_result(manager, output, out_base_idx);
                        
                        idx_in = 0; // Reset input tracking
                    }
                }
            }
        }
    }
    return 1;
}

int PIMupdate(PIM_MANAGER *manager, PIM_BUFFER *pimbf, uint16_t *new_vec, 
                int b, int h, int seq_idx, 
                int n_head, int s_len, int h_dim, int is_k) 
{
    /* this function writes one element at a time, both in the K case
     * (a run, but guarded element by element) and in the V case (a scatter).  An
     * element narrower than a byte would need the byte read first, which is not
     * implemented.  The check
     * is here and not at file scope so that a kernel which does not call this
     * function still builds for such a format. */
    if (ELEMENT_BITS_ < 8) {
        printf("[Error] PIMupdate: element width %d bits is narrower than a byte, "
               "which is not supported yet\n", ELEMENT_BITS_);
        return 0;
    }

    int n_ch = manager->ch_end - manager->ch_begin;
    int n_bg = NUM_BGS;
    int n_bk = NUM_BANKS;
    int total_banks = n_ch * n_bg * n_bk;

    long total_elems_per_batch = (long)n_head * s_len * h_dim;
    long elems_per_bank = total_elems_per_batch / total_banks;

    if (elems_per_bank == 0) {
        printf("[Error] PIMupdateKV: Data size too small for bank partitioning.\n");
        return 0;
    }

    long batch_base_offset = (long)b * elems_per_bank;

    if (is_k) {
        long logical_start_idx = (long)h * (s_len * h_dim) + (long)seq_idx * h_dim;

        for (int d = 0; d < h_dim; d += WORD_SIZE) {
            long current_logical_idx = logical_start_idx + d;

            int target_bank_idx = current_logical_idx / elems_per_bank;
            long offset_in_bank = current_logical_idx % elems_per_bank;

            long total_offset = batch_base_offset + offset_in_bank;

            long word_chunk_idx = total_offset / WORD_SIZE;

            int row = word_chunk_idx / ELEM_COLS + pimbf->row_idx;
            int col = word_chunk_idx % ELEM_COLS;

            int bk = target_bank_idx % n_bk;
            int tmp = target_bank_idx / n_bk;
            int bg = tmp % n_bg;
            int ch = tmp / n_bg + manager->ch_begin;

            uint64_t addr = addr_gen(ch, 0, bg, bk, row, col);

#if TRACE_MODE
            printf("Addr ch: %d, bg: %d, bk: %d, row: %d, col: %d\n", ch, bg, bk, row, col);
#else
            for (int w = 0; w < WORD_SIZE; w++) {
                if (d + w >= h_dim) break;

                uint64_t byte_offset = addr + w * STORE_BYTES;
                volatile uint8_t *dst = (volatile uint8_t *)manager->pim_base + byte_offset;
#if STORE_BYTES == 2
                *(volatile uint16_t *)dst = new_vec[d + w];
#else
                *dst = ((const uint8_t *)new_vec)[d + w];
#endif
            }
#endif
        }
    }
    // --- CASE 2: V Cache (Scatter Update) ---
    else {
        long head_base_idx = (long)h * (h_dim * s_len);

        for (int d = 0; d < h_dim; d++) {
            long current_logical_idx = head_base_idx + (long)d * s_len + seq_idx;

            int target_bank_idx = current_logical_idx / elems_per_bank;
            long offset_in_bank = current_logical_idx % elems_per_bank;
            long total_offset = batch_base_offset + offset_in_bank;

            long word_chunk_idx = total_offset / WORD_SIZE;
            int word_internal_offset = total_offset % WORD_SIZE; // 0 ~ 15

            int row = word_chunk_idx / ELEM_COLS + pimbf->row_idx;
            int col = word_chunk_idx % ELEM_COLS; // 0, 1, 2...

            int bk = target_bank_idx % n_bk;
            int tmp = target_bank_idx / n_bk;
            int bg = tmp % n_bg;
            int ch = tmp / n_bg + manager->ch_begin;

            uint64_t addr = addr_gen(ch, 0, bg, bk, row, col);
#if TRACE_MODE
            printf("Addr ch: %d, bg: %d, bk: %d, row: %d, col: %d\n", ch, bg, bk, row, col);
#else
            uint64_t byte_offset = addr + (uint64_t)word_internal_offset * STORE_BYTES;
            volatile uint8_t *dst = (volatile uint8_t *)manager->pim_base + byte_offset;
#if STORE_BYTES == 2
            *(volatile uint16_t *)dst = new_vec[d];
#else
            *dst = ((const uint8_t *)new_vec)[d];
#endif
#endif
        }
    }

    return 1;
}

int PIMupdateKV(PIM_MANAGER *manager, PIM_BUFFER *pimbf, uint16_t *new_vec_batch, 
                              int batch_size, int seq_idx, 
                              int n_head, int s_len, int h_dim, int is_k) 
{
    long size_per_batch = (long)n_head * h_dim;

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < n_head; h++) {
            long vec_offset = (long)b * size_per_batch + (long)h * h_dim;

            uint16_t *current_vec_ptr = new_vec_batch + vec_offset;
            int ret = PIMupdate(manager, pimbf, current_vec_ptr, b, h, seq_idx, n_head, s_len, h_dim, is_k);
            
            if (!ret) {
                printf("[Error] Failed to update KV at Batch:%d, Head:%d, Seq:%d\n", b, h, seq_idx);
                return 0;
            }
        }
    }
    return 1;
}

uint64_t addr_gen(unsigned int ch, unsigned int rank, unsigned int bg, unsigned int ba, unsigned int row, unsigned int col)
{
    uint64_t addr = 0;

    // Ch
    addr |= (uint64_t)ch;
    addr <<= NUM_RANK_BIT_;

    // Ra
    addr |= (uint64_t)rank;
    addr <<= NUM_BG_BIT_;

    // Bg
    addr |= (uint64_t)bg;
    addr <<= NUM_BANK_BIT_;

    // Bk
    addr |= (uint64_t)ba;
    addr <<= NUM_ROW_BIT_;

    // Ro
    addr |= (uint64_t)row;
    addr <<= NUM_COL_BIT_;

    // Ca
    addr |= (uint64_t)col;
    addr <<= NUM_OFFSET_BIT_;

    return addr;
}

/* The three steps a matrix-vector product is made of, and the bias load, exported so
 * that a kernel whose operand set is decided at run time can issue them itself.
 * PIMgemv walks a whole matrix and so decides its own addresses; a vector index knows
 * which vectors it wants only after the previous distances have been compared, and
 * that decision cannot be pushed down here.  These four are the same calls PIMgemv
 * makes, in the same order, so both kernels address memory the same way. */
void PIMloadInput(PIM_MANAGER *manager, int row_addr, int columns) {
    load_input_to_pim(manager, row_addr, columns);
}

void PIMmacAllBank(PIM_MANAGER *manager, int row_addr, int col_addr) {
    execute_pim_mac(manager, row_addr, col_addr);
}

void PIMreadMac(PIM_MANAGER *manager, uint16_t *output, int output_base_idx) {
    read_pim_result(manager, output, output_base_idx);
}

/* The bias the Euclidean distance needs: one value per bank, written into the
 * accumulators before the compute commands land on top of them. */
void PIMwriteBias(PIM_MANAGER *manager, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_wr_bias((void *)manager->pim_base, addr_gen(ch, 0, 0, 0, row_addr, col_addr));
    }
}

/* The same three steps addressed one bank at a time, which is what a distance computed
 * as a sum of squared differences needs: the difference is formed in the addressed
 * bank, so the bank and not the batch is the unit of work.  One column of the operand
 * rather than a range, because that form moves a burst of the query in between every
 * pair of compute commands. */
void PIMloadInputColumn(PIM_MANAGER *manager, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_copy_bkgb((void *)manager->pim_base,
                      addr_gen(ch, 0, 0, 0, row_addr, col_addr));
    }
}

void PIMafSingleBank(PIM_MANAGER *manager, int bg, int bk, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_af_sbk((void *)manager->pim_base,
                   addr_gen(ch, 0, bg, bk, row_addr, col_addr));
    }
}

void PIMmacSingleBank(PIM_MANAGER *manager, int bg, int bk, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_mac_sbk((void *)manager->pim_base,
                    addr_gen(ch, 0, bg, bk, row_addr, col_addr));
    }
}

/* The commands an embedding lookup and the element-wise kernels need, exported the
 * same way and for the same reason: which rows they touch is decided at run time, by an
 * index array or by where a layer put its operands, so the kernel issues them itself.
 *
 * The scope of each is the device model's: the global-buffer-to-bank copy addresses one
 * bank, the element-wise commands address a bank group, and the activation commands
 * address every bank of the channel. */
void PIMcopyGlobalToBank(PIM_MANAGER *manager, int bg, int bk, int row_addr,
                         int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_copy_gbbk((void *)manager->pim_base,
                      addr_gen(ch, 0, bg, bk, row_addr, col_addr));
    }
}

void PIMelementwiseAdd(PIM_MANAGER *manager, int bg, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_ewadd((void *)manager->pim_base,
                  addr_gen(ch, 0, bg, 0, row_addr, col_addr));
    }
}

void PIMelementwiseMultiply(PIM_MANAGER *manager, int bg, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_ewmul((void *)manager->pim_base,
                  addr_gen(ch, 0, bg, 0, row_addr, col_addr));
    }
}

void PIMwriteActivationTable(PIM_MANAGER *manager, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_wr_aflut((void *)manager->pim_base,
                     addr_gen(ch, 0, 0, 0, row_addr, col_addr));
    }
}

void PIMactivateAllBank(PIM_MANAGER *manager, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        aim_af_abk((void *)manager->pim_base,
                   addr_gen(ch, 0, 0, 0, row_addr, col_addr));
    }
}

void PIMreadActivation(PIM_MANAGER *manager, uint16_t *output, int output_base_idx,
                       int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        uint16_t value = aim_rd_af((void *)manager->pim_base,
                                   addr_gen(ch, 0, 0, 0, row_addr, col_addr));
        output[output_base_idx + ch] = value;
    }
}

/* The accumulator of one bank.  PIMreadMac reads the address every bank's result is
 * drained through for an all-bank batch; this names the bank, because in the difference
 * mapping each bank's accumulator holds a different vector's distance. */
void PIMreadMacBank(PIM_MANAGER *manager, uint16_t *output, int output_base_idx,
                    int bg, int bk, int row_addr, int col_addr) {
    for (int ch = manager->ch_begin; ch < manager->ch_end; ch++) {
        uint16_t mac_result = aim_rd_mac((void *)manager->pim_base,
                                         addr_gen(ch, 0, bg, bk, row_addr, col_addr));
        output[output_base_idx + ch] = mac_result;
    }
}
