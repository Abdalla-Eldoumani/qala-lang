        .data
.Lfmt_0:  .string "%lld\n"
.Lfmt_1:  .string "error: integer overflow\n"

        .text

        .balign 4
        .type   sum, @function
sum:
        stp     x29, x30, [sp, -48]!
        mov     x29, sp
        str     x0, [x29, 16]  // n
        mov     x0, 1
        str     x0, [x29, 24]  // i
        ldr     x0, [x29, 16]  // n
        str     x0, [x29, 32]  // last
        b       .Lfor_test_2
.Lfor_body_0:
        ldr     x0, [x29, 24]  // i
        str     x0, [x29, 40]  // arg 0
        ldr     x1, [x29, 40]
        ldr     x0, =.Lfmt_0
        bl      printf
.Lfor_next_1:
        ldr     x0, [x29, 24]  // i
        add     x0, x0, 1
        str     x0, [x29, 24]  // i
.Lfor_test_2:
        ldr     x0, [x29, 24]  // i
        ldr     x9, [x29, 32]  // last
        cmp     x0, x9
        b.lt    .Lfor_body_0
.Lfor_end_3:
        ldr     x0, [x29, 16]  // n
        str     x0, [x29, 24]  // left side
        mov     x0, 2
        ldr     x9, [x29, 24]  // left side
        sdiv    x0, x9, x0
        str     x0, [x29, 24]  // left side
        mov     x0, 1
        ldr     x9, [x29, 24]  // left side
        adds    x0, x9, x0
        b.vs    .Loverflow
        b       .Lsum_epilogue
.Lsum_epilogue:
        ldp     x29, x30, [sp], 48
        ret

.Loverflow:
        ldr     x19, =.Lfmt_1
        b       .Lstop

.Lstop:
        mov     x0, 0
        bl      fflush
        ldr     x0, =stderr
        ldr     x0, [x0]
        mov     x1, x19
        bl      fprintf
        mov     x0, 1
        bl      exit
