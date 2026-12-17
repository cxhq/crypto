.macro cx_keccak_chi b0, b1, b2, b3, b4, r0, r1, r2, r3, r4
    // Save the last two masks before overwriting b0 and b1.
    bic x27, \b0, \b4, ror #((\r0 - \r4) & 63)
    bic x28, \b1, \b0, ror #((\r1 - \r0) & 63)
    bic x30, \b2, \b1, ror #((\r2 - \r1) & 63)
    eor \b0, \b0, x30, ror #((\r0 - \r2) & 63)
    bic x30, \b3, \b2, ror #((\r3 - \r2) & 63)
    eor \b1, \b1, x30, ror #((\r1 - \r3) & 63)
    bic x30, \b4, \b3, ror #((\r4 - \r3) & 63)
    eor \b2, \b2, x30, ror #((\r2 - \r4) & 63)
    eor \b3, \b3, x27, ror #((\r3 - \r0) & 63)
    eor \b4, \b4, x28, ror #((\r4 - \r1) & 63)
.endm

.macro cx_keccak_round count, rc, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24
    // Three saved lanes make room for the column parities.
    str \a0, [sp, #0]
    str \a2, [sp, #8]
    str \a3, [sp, #16]
    eor x28, \a23, \a3, ror #63
    eor x27, \a5, \a0, ror #49
    eor x28, x28, \a8, ror #38
    eor x27, x27, \a10, ror #26
    eor x28, x28, \a13, ror #47
    eor x27, x27, \a15, ror #36
    eor x28, x28, \a18, ror #48
    eor x27, x27, \a20, ror #9
    eor \a3, \a2, \a7, ror #18
    eor \a0, \a4, \a9, ror #25
    eor \a3, \a3, \a12, ror #39
    eor \a0, \a0, \a14, ror #46
    eor \a3, \a3, \a17, ror #53
    eor \a0, \a0, \a19, ror #51
    eor \a3, \a3, \a22, ror #60
    eor \a0, \a0, \a24, ror #40
    eor \a2, \a1, \a6, ror #60
    eor \a2, \a2, \a11, ror #18
    eor \a2, \a2, \a16, ror #30
    eor \a2, \a2, \a21, ror #54
    // Overwrite a parity after its last use in theta.
    eor x30, \a3, x27, ror #37
    eor \a3, \a3, \a0, ror #20
    eor \a0, \a0, \a2, ror #61
    eor \a2, x28, \a2, ror #40
    eor x28, x27, x28, ror #9
    eor \a1, x30, \a1, ror #20
    eor \a4, x28, \a4, ror #50
    eor \a5, \a0, \a5, ror #15
    eor \a6, x30, \a6, ror #16
    eor \a7, \a2, \a7, ror #39
    eor \a8, \a3, \a8, ror #18
    eor \a9, x28, \a9, ror #11
    eor \a10, \a0, \a10, ror #41
    eor \a11, x30, \a11, ror #38
    eor \a12, \a2, \a12, ror #60
    eor \a13, \a3, \a13, ror #27
    eor \a14, x28, \a14, ror #32
    eor \a15, \a0, \a15, ror #51
    eor \a16, x30, \a16, ror #50
    eor \a17, \a2, \a17, ror #10
    eor \a18, \a3, \a18, ror #28
    eor \a19, x28, \a19, ror #37
    eor \a20, \a0, \a20, ror #24
    eor \a21, x30, \a21, ror #10
    eor \a22, \a2, \a22, ror #17
    eor \a23, \a3, \a23, ror #44
    eor \a24, x28, \a24, ror #26
    ldr x27, [sp, #0]
    eor \a0, \a0, x27
    ldr x27, [sp, #8]
    eor \a2, \a2, x27, ror #21
    ldr x27, [sp, #16]
    eor \a3, \a3, x27, ror #43
    cx_keccak_chi \a0, \a6, \a12, \a18, \a24, 0, 2, 21, 42, 0
    cx_keccak_chi \a3, \a9, \a10, \a16, \a22, 49, 6, 3, 3, 39
    cx_keccak_chi \a1, \a7, \a13, \a19, \a20, 23, 48, 46, 58, 18
    cx_keccak_chi \a4, \a5, \a11, \a17, \a23, 13, 36, 32, 57, 13
    cx_keccak_chi \a2, \a8, \a14, \a15, \a21, 40, 12, 25, 41, 24
    ldr x27, [sp, #24]
    ldr x27, [x27, #\rc]
    eor \a0, \a0, x27
    // The FIPS 202 pi mapping supplies the lane order of the next round.
    .if \count > 1
        cx_keccak_round (\count-1), (\rc+8), \a0, \a6, \a12, \a18, \a24, \a3, \a9, \a10, \a16, \a22, \a1, \a7, \a13, \a19, \a20, \a4, \a5, \a11, \a17, \a23, \a2, \a8, \a14, \a15, \a21
    .endif
.endm
sub sp, sp, #32
str x27, [sp, #24]
cx_keccak_round 12, 0, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17, x20, x21, x22, x23, x24, x25, x26
add sp, sp, #32
.purgem cx_keccak_round
.purgem cx_keccak_chi
