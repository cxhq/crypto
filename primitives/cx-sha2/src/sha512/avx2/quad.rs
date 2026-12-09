//! Four blocks share a ZMM schedule. The first lane expands all eighty keyed words
//! while the other lanes wait only for the chaining state. A message shorter than
//! 112 bytes is loaded and padded with masked loads, so it needs no copy.

use super::{BLOCK, K512};
use core::mem::MaybeUninit;

/// AMD family 1Ah (Zen 5, where this was measured) with AVX-512F and BW usable. Other
/// AVX-512 cores are unmeasured: Zen 4 splits 512-bit operations in two and Intel clocks
/// depend on the model. The family needs CPUID, which is slow, so the answer is cached.
#[cfg(feature = "std")]
pub(super) fn detected() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static FAMILY_1A: AtomicU8 = AtomicU8::new(0);
    match FAMILY_1A.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && amd_family_1a();
            FAMILY_1A.store(if yes { 2 } else { 1 }, Relaxed);
            yes
        }
    }
}

/// A build without `std` reads no CPUID, so it never picks this kernel.
#[cfg(not(feature = "std"))]
pub(super) fn detected() -> bool {
    false
}

#[cfg(feature = "std")]
fn amd_family_1a() -> bool {
    use core::arch::x86_64::__cpuid;
    // CPUID faults inside an SGX enclave, and SGX runs only on Intel.
    if cfg!(target_env = "sgx") {
        return false;
    }
    // Faults where ARCH_SET_CPUID disabled CPUID, like std's detection.
    #[allow(unused_unsafe)]
    // SAFETY: every x86-64 processor has CPUID leaves 0 and 1.
    let (vendor, info) = unsafe { (__cpuid(0), __cpuid(1)) };
    let amd = [vendor.ebx, vendor.edx, vendor.ecx] == [0x6874_7541, 0x6974_6e65, 0x444d_4163];
    // Family 1Ah: base family 0xF, extended family 0xB.
    amd && (info.eax >> 8 & 0xf, info.eax >> 20 & 0xff) == (0xf, 0xb)
}

// 40 rows of W + K for four blocks, then the groups left and the next group's first block.
#[repr(C, align(64))]
struct Frame([MaybeUninit<[u64; 8]>; 41]);

#[repr(C, align(64))]
struct Constants {
    k: [[u64; 8]; 40],
    reverse: [u8; 16],
}

static TABLE: Constants = {
    let mut k = [[0; 8]; 40];
    let mut i = 0;
    while i < 40 {
        let (a, b) = (K512.0[2 * i], K512.0[2 * i + 1]);
        k[i] = [a, b, a, b, a, b, a, b];
        i += 1;
    }
    Constants {
        k,
        reverse: [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8],
    }
};

// Rounds rotate register names. Each new row spans two or four scalar rounds.
// Feed D before choice and Sigma1 are ready. B&C and A&(B xor C) are disjoint,
// so they can be added separately to the new A.
macro_rules! macros {
    () => {
        r".macro cx_round a,b,c,d,e,f,g,h,x,y,off,phase,count,w0,w1,w4,w5,w7,key
            .macro cx_part part
                .if \count
                    cx_next \w0,\w1,\w4,\w5,\w7,\key,(8*\phase+\part)
                .endif
            .endm
            cx_part 0
            add \h, [rsi + \off]
            mov \y, \f
            xor \y, \g
            cx_part 1
            and \y, \e
            rorx r12, \e, 18
            rorx r13, \e, 41
            xor \y, \g
            cx_part 2
            xor r12, r13
            lea \d, [\d+\h]
            add \h, \y
            cx_part 3
            lea \d, [\d+\y]
            mov \x, \b
            and \x, \c
            lea \h, [\h+\x]
            cx_part 4
            mov \x, \b
            xor \x, \c
            and \x, \a
            cx_part 5
            add \h, \x
            rorx r13, \e, 14
            xor r12, r13
            add \d, r12
            cx_part 6
            add \h, r12
            rorx r12, \a, 39
            rorx r13, \a, 34
            cx_part 7
            xor r12, r13
            rorx r13, \a, 28
            xor r12, r13
            add \h, r12
            .purgem cx_part
        .endm
        .macro cx_next w0,w1,w4,w5,w7,off,slot
            .if \slot == 0
                vpalignr zmm9, \w5, \w4, 8
                vpalignr zmm8, \w1, \w0, 8
            .elseif \slot == 1
                vpaddq \w0, \w0, zmm9
            .elseif \slot == 4
                vprorq zmm10, zmm8, 1
                vprorq zmm11, zmm8, 8
            .elseif \slot == 5
                vpsrlq zmm8, zmm8, 7
                vpternlogq zmm8, zmm10, zmm11, 0x96
            .elseif \slot == 7
                vprorq zmm10, \w7, 19
            .elseif \slot == 8
                vprorq zmm11, \w7, 61
                vpsrlq zmm9, \w7, 6
            .elseif \slot == 10
                vpaddq \w0, \w0, zmm8
            .elseif \slot == 11
                vpternlogq zmm9, zmm10, zmm11, 0x96
                vpaddq \w0, \w0, zmm9
            .elseif \slot == 13
                vpaddq zmm8, \w0, [rdi + \off]
            .elseif \slot == 14
                vmovdqa64 [rsi + 512+\off], zmm8
            .endif
        .endm
        .macro cx_state feed,ptr
            vmovq \ptr,xmm14
            .macro cx_word reg,off
                .if \feed
                    add \reg,[\ptr+\off]
                    mov [\ptr+\off],\reg
                .else
                    mov \reg,[\ptr+\off]
                .endif
            .endm
            cx_word rax,0
            cx_word {s1},8
            cx_word rcx,16
            cx_word r8,32
            cx_word r9,40
            cx_word r10,48
            cx_word r11,56
            cx_word rdx,24
            .purgem cx_word
        .endm
        .macro cx_step i,stride,phase=0,count=0,w0=0,w1=0,w4=0,w5=0,w7=0,key=0
            .macro cx_regs a,b,c,d,e,f,g,h,x,y
                cx_round \a,\b,\c,\d,\e,\f,\g,\h,\x,\y,((\i/2)*\stride+(\i%2)*8),\phase,\count,\w0,\w1,\w4,\w5,\w7,\key
            .endm
            .if (\i%8) == 0
                cx_regs rax,{s1},rcx,rdx,r8,r9,r10,r11,r14,r15
            .elseif (\i%8) == 1
                cx_regs r11,rax,{s1},rcx,rdx,r8,r9,r10,r15,r14
            .elseif (\i%8) == 2
                cx_regs r10,r11,rax,{s1},rcx,rdx,r8,r9,r14,r15
            .elseif (\i%8) == 3
                cx_regs r9,r10,r11,rax,{s1},rcx,rdx,r8,r15,r14
            .elseif (\i%8) == 4
                cx_regs r8,r9,r10,r11,rax,{s1},rcx,rdx,r14,r15
            .elseif (\i%8) == 5
                cx_regs rdx,r8,r9,r10,r11,rax,{s1},rcx,r15,r14
            .elseif (\i%8) == 6
                cx_regs rcx,rdx,r8,r9,r10,r11,rax,{s1},r14,r15
            .else
                cx_regs {s1},rcx,rdx,r8,r9,r10,r11,rax,r15,r14
            .endif
            .purgem cx_regs
        .endm
        .macro cx_plain stride
            .irp i,0,1,2,3,4,5,6,7
                cx_step \i,\stride
            .endr
            add rsi,4*\stride
        .endm
        .macro cx_ring width,count,stride
            .macro cx_row id,w0,w1,w4,w5,w7
                .irp j,0,1,2,3
                    .if \j < \count
                        cx_step (\id*\count+\j),\stride,\j,\count,\width\()\w0,\width\()\w1,\width\()\w4,\width\()\w5,\width\()\w7,(\id*\stride)
                    .endif
                .endr
            .endm
            cx_row 0,0,1,4,5,7
            cx_row 1,1,2,5,6,0
            cx_row 2,2,3,6,7,1
            cx_row 3,3,4,7,0,2
            cx_row 4,4,5,0,1,3
            cx_row 5,5,6,1,2,4
            cx_row 6,6,7,2,3,5
            cx_row 7,7,0,3,4,6
            .purgem cx_row
        .endm
        .macro cx_seed w,x,off
            vmovdqu \x,[r12+\off]
            vinserti32x4 \w,\w,[r13+\off],1
            vinserti32x4 \w,\w,[r14+\off],2
            vinserti32x4 \w,\w,[r15+\off],3
            vpshufb \w,\w,zmm12
            vpaddq zmm8,\w,[rdi+4*\off]
            vmovdqa64 [rsi+4*\off],zmm8
        .endm
        .macro cx_tail w,off,len
            bzhi r13,r13,\len
            kmovq k1,r13
            vmovdqu8 \w{{k1}}{{z}},[r12+\off]
            inc r13
            kmovq k1,r13
            vmovdqu8 \w{{k1}},zmm10
        .endm"
    };
}

/// # Safety
/// The CPU must support AVX2, BMI2, AVX-512F and AVX-512BW. A null second pointer
/// selects one message of `count_or_len` bytes, fewer than 112, at the first pointer.
/// Otherwise all four pointers address readable blocks, of which the first `lanes`, one
/// to four, are hashed; `count_or_len` counts groups, at least one, and with more than
/// one, each group's four blocks follow the previous group's in memory.
#[target_feature(enable = "avx,avx2,bmi2")]
#[inline(never)]
unsafe fn groups(state: &mut [u64; 8], ptrs: [*const u8; 4], lanes: usize, count_or_len: usize) {
    debug_assert!(if ptrs[1].is_null() {
        lanes == 1 && count_or_len < BLOCK - 16
    } else {
        (1..=4).contains(&lanes) && count_or_len != 0 && ptrs.iter().all(|p| !p.is_null())
    });
    let mut frame = Frame([MaybeUninit::uninit(); 41]);
    let p = frame.0.as_mut_ptr() as usize as u64;
    let end = p + 2560;
    // SAFETY: the masks read only the short message's bytes. Every keyed row is written
    // before it is read. Between groups, rsi rounded down to 64 bytes addresses the fields
    // after the rows. The CPU features are the caller's guarantee.
    unsafe {
        core::arch::asm!(
            macros!(),
            r"mov [rsi+2560],rdx
            mov [rsi+2568],r12
            cx_state 0,rdx
        6:
            vbroadcasti32x4 zmm12,[rdi+2560]
            test r13,r13
            jnz 7f
            mov r13,-1
            mov r14,128
            vpbroadcastb zmm10,r14d
            mov r15,[rsi+2560]
            mov qword ptr [rsi+2560],1
            cmp r15,64
            jae 8f
            cx_tail zmm0,0,r15
            vpxord zmm4,zmm4,zmm4
            jmp 9f
        8:
            vmovdqu64 zmm0,[r12]
            lea r14,[r15-64]
            cx_tail zmm4,64,r14
        9:
            vpshufb zmm0,zmm0,zmm12
            vpshufb zmm4,zmm4,zmm12
            vextracti32x4 xmm1,zmm0,1
            vextracti32x4 xmm2,zmm0,2
            vextracti32x4 xmm3,zmm0,3
            vextracti32x4 xmm5,zmm4,1
            vextracti32x4 xmm6,zmm4,2
            shl r15,3
            vmovq xmm7,r15
            vpslldq xmm7,xmm7,8
            .irp n,0,1,2,3,4,5,6,7
                vpaddq zmm8,zmm\n,[rdi+64*\n]
                vmovdqa64 [rsi+64*\n],zmm8
            .endr
            jmp 20f
        7:
            .irp n,0,1,2,3,4,5,6,7
                cx_seed zmm\n,xmm\n,(16*\n)
            .endr
        20:
            add rdi,512
            .p2align 5
        2:
            cx_ring zmm,2,64
            add rsi,512
            add rdi,512
            vmovq r13,xmm13
            lea r13,[r13-512]
            cmp rsi,r13
            jne 2b
            .p2align 5
        3:
            cx_plain 64
            vmovq r13,xmm13
            cmp rsi,r13
            jne 3b
            cx_state 1,r12
            vmovq r12,xmm15
            cmp rsi,r12
            je 4f
            sub rsi,2560-16
            lea r12,[rsi+2560]
            vmovq xmm13,r12
            jmp 3b
        4:
            and rsi,-64
            sub qword ptr [rsi],1
            jz 5f
            mov r12,[rsi+8]
            add r12,512
            mov [rsi+8],r12
            lea r13,[r12+128]
            lea r14,[r12+256]
            lea r15,[r12+384]
            vmovq xmm13,rsi
            sub rsi,2560
            sub rdi,2560
            jmp 6b
        5:
            vzeroupper
            .purgem cx_tail
            .purgem cx_seed
            .purgem cx_ring
            .purgem cx_plain
            .purgem cx_step
            .purgem cx_state
            .purgem cx_next
            .purgem cx_round",
            s1 = out(reg) _,
            inout("r12") ptrs[0] as usize as u64 => _,
            inout("r13") ptrs[1] as usize as u64 => _,
            inout("r14") ptrs[2] as usize as u64 => _,
            inout("r15") ptrs[3] as usize as u64 => _,
            inout("rsi") p => _, inout("rdi") core::ptr::addr_of!(TABLE) as usize as u64 => _,
            // vzeroupper clears the upper halves of all sixteen, so none is input-only.
            inout("xmm13") end => _, inout("xmm14") state.as_mut_ptr() as usize as u64 => _,
            inout("xmm15") end + (lanes as u64 - 1) * 16 => _, out("k1") _,
            inout("rdx") count_or_len as u64 => _, out("r10") _, out("r11") _, out("rax") _,
            out("rcx") _, out("r8") _, out("r9") _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _, out("ymm12") _,
        );
    }
}

/// Compress `data` and then `padding` as one sequence of blocks.
///
/// # Safety
/// The CPU must support AVX2, BMI2, AVX-512F and AVX-512BW. Both spans hold whole blocks.
#[target_feature(enable = "avx,avx2,bmi2")]
pub(super) unsafe fn blocks(state: &mut [u64; 8], data: &[u8], padding: &[u8]) {
    let count = data.len() / (4 * BLOCK);
    let (whole, rest) = data.split_at(count * 4 * BLOCK);
    // SAFETY: whole supplies four blocks per group. A partial group repeats lane zero in
    // its unused lanes, so every pointer is readable.
    unsafe {
        if count != 0 {
            let ptrs = core::array::from_fn(|i| whole.as_ptr().add(i * BLOCK));
            groups(state, ptrs, 4, count);
        }
        let mut tail = rest.chunks_exact(BLOCK).chain(padding.chunks_exact(BLOCK));
        while let Some(first) = tail.next() {
            let mut rows = [first.as_ptr(); 4];
            let mut count = 1;
            for (dst, block) in rows[1..].iter_mut().zip(&mut tail) {
                *dst = block.as_ptr();
                count += 1;
            }
            groups(state, rows, count, 1);
        }
    }
}

/// One-shot digest of fewer than 112 bytes from the chaining value `h`.
///
/// # Safety
/// The CPU must support AVX2, BMI2, AVX-512F and AVX-512BW.
#[target_feature(enable = "avx,avx2,bmi2")]
pub(super) unsafe fn short(h: &mut [u64; 8], data: &[u8]) {
    debug_assert!(data.len() < BLOCK - 16);
    let mut ptrs = [core::ptr::null(); 4];
    ptrs[0] = data.as_ptr();
    // SAFETY: the null second pointer selects masked padding. The caller established the
    // features and the length.
    unsafe { groups(h, ptrs, 1, data.len()) }
}
