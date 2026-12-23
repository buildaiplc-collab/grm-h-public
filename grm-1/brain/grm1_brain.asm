; =============================================================================
; GRM-1 BRAIN  -  x86-64 Linux, NASM, no libc
;
;   usage:  grm1_brain model.wmm [max_tokens] < prompt.u32 > reply.u32
;
;   stdin  : raw little-endian u32 codes (the prompt, already encoded by worker.med)
;   stdout : raw little-endian u32 codes (the generated reply)
;
; Pipeline implemented here (see GRM-1 architecture description):
;   01 block decomposition   code32 -> hi16 | lo16
;   02 parallel decoders     16 bit -> 4 nibbles / 15.0   (R1, R2)
;   03 low-level decimal     MR[i][j] = R1[i] * R2[j]      (4x4, FP32)
;   04 context               ctxA = dA*ctxA + MR ; ctxB = dB*ctxB + MR
;   05 sequence generation   x = [MR | ctxA | ctxB]  (48 floats)
;                            h = relu(W1 x + b1) ; logits = W2 h + b2 ; argmax
;                            NID(argmax) -> code32 (table inside model.wmm)
;   06 fourth-decimal check  ctrl = sum(MR of selected token)
;                            d4   = round(ctrl * 10000) mod 10
;                            d4 == ref_digit -> CONTINUE, else STOP
;
; model.wmm layout (little endian):
;   0   u32 magic 'WMM1'      4  u32 version      8  u32 V (vocab / NIDs)
;   12  u32 H (hidden, %4==0) 16 u32 IN (=48)     20 u32 ref_digit
;   24  u32 bos_id            28 u32 eos_id       32 u32 default max_len
;   36  f32 decay_a           40 f32 decay_b      44..63 reserved
;   64  u32 codes[V]          then f32 W1[H][IN], b1[H], W2[V][H], b2[V]
;
; exit codes: 0 ok, 1 bad args / cannot open, 2 bad model, 3 empty prompt
; =============================================================================

bits 64

%define SYS_READ   0
%define SYS_WRITE  1
%define SYS_OPEN   2
%define SYS_CLOSE  3
%define SYS_EXIT   60

%define MODEL_MAX  (48*1024*1024)
%define IN_MAX     65536            ; prompt tokens
%define OUT_MAX    8192             ; generated tokens
%define H_MAX      1024
%define IN_DIM     48

section .rodata align=16
align 4
c15:        dd 15.0
c10000:     dd 10000.0
neginf:     dd -3.0e38
zero:       dd 0.0

section .bss align=16
align 16
x:          resd IN_DIM             ; [0..15]=MR  [16..31]=ctxA  [32..47]=ctxB
hidden:     resd H_MAX
r1:         resd 4
r2:         resd 4
model:      resb MODEL_MAX
inbuf:      resd IN_MAX
outbuf:     resd OUT_MAX

; parsed header / pointers
V:          resq 1
H:          resq 1
hbytes:     resq 1
ref_digit:  resq 1
max_len:    resq 1
decay_a:    resd 1
decay_b:    resd 1
p_codes:    resq 1
p_w1:       resq 1
p_b1:       resq 1
p_w2:       resq 1
p_b2:       resq 1

section .text
global _start

; -----------------------------------------------------------------------------
_start:
    mov     rax, [rsp]              ; argc
    cmp     rax, 2
    jb      fail_args
    mov     rdi, [rsp+16]           ; argv[1] = model path

    ; ---- load model.wmm --------------------------------------------------
    mov     eax, SYS_OPEN
    xor     esi, esi                ; O_RDONLY
    xor     edx, edx
    syscall
    test    rax, rax
    js      fail_args
    mov     r12, rax                ; fd
    lea     rsi, [model]
    xor     r13, r13                ; bytes read
.rd_model:
    mov     eax, SYS_READ
    mov     rdi, r12
    lea     rsi, [model + r13]
    mov     rdx, MODEL_MAX
    sub     rdx, r13
    syscall
    test    rax, rax
    jle     .rd_model_done
    add     r13, rax
    jmp     .rd_model
.rd_model_done:
    mov     eax, SYS_CLOSE
    mov     rdi, r12
    syscall

    cmp     r13, 64
    jb      fail_model
    cmp     dword [model], 0x314D4D57       ; 'WMM1'
    jne     fail_model
    cmp     dword [model+16], IN_DIM
    jne     fail_model

    mov     eax, [model+8]
    mov     [V], rax
    mov     eax, [model+12]
    mov     [H], rax
    test    eax, 3
    jnz     fail_model
    cmp     rax, H_MAX
    ja      fail_model
    shl     rax, 2
    mov     [hbytes], rax
    mov     eax, [model+20]
    mov     [ref_digit], rax
    mov     eax, [model+32]
    mov     [max_len], rax
    mov     eax, [model+36]
    mov     [decay_a], eax
    mov     eax, [model+40]
    mov     [decay_b], eax

    ; optional argv[2] = max_tokens (decimal)
    mov     rax, [rsp]
    cmp     rax, 3
    jb      .no_max
    mov     rsi, [rsp+24]
    xor     eax, eax
.atoi:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .atoi_done
    imul    rax, rax, 10
    add     rax, rcx
    inc     rsi
    jmp     .atoi
.atoi_done:
    test    rax, rax
    jz      .no_max
    mov     [max_len], rax
.no_max:
    cmp     qword [max_len], OUT_MAX
    jbe     .max_ok
    mov     qword [max_len], OUT_MAX
.max_ok:

    ; ---- pointers into the model blob -------------------------------------
    lea     rax, [model + 64]
    mov     [p_codes], rax
    mov     rcx, [V]
    lea     rax, [rax + rcx*4]
    mov     [p_w1], rax
    mov     rcx, [H]
    imul    rcx, rcx, IN_DIM*4
    add     rax, rcx
    mov     [p_b1], rax
    mov     rcx, [hbytes]
    add     rax, rcx
    mov     [p_w2], rax
    mov     rcx, [V]
    imul    rcx, [hbytes]
    add     rax, rcx
    mov     [p_b2], rax
    mov     rcx, [V]
    lea     rax, [rax + rcx*4]
    lea     rdx, [model + r13]
    cmp     rax, rdx
    ja      fail_model              ; file shorter than header promises

    ; ---- read prompt codes from stdin ---------------------------------------
    xor     r13, r13
.rd_in:
    mov     eax, SYS_READ
    xor     edi, edi
    lea     rsi, [inbuf + r13]
    mov     rdx, IN_MAX*4
    sub     rdx, r13
    syscall
    test    rax, rax
    jle     .rd_in_done
    add     r13, rax
    jmp     .rd_in
.rd_in_done:
    shr     r13, 2                  ; n prompt tokens
    jz      fail_prompt

    ; ---- feed prompt (context build-up) -------------------------------------
    xorps   xmm0, xmm0
    movaps  [x+64], xmm0            ; clear ctxA / ctxB
    movaps  [x+80], xmm0
    movaps  [x+96], xmm0
    movaps  [x+112], xmm0
    movaps  [x+128], xmm0
    movaps  [x+144], xmm0
    movaps  [x+160], xmm0
    movaps  [x+176], xmm0
    xor     rbx, rbx
.feed:
    mov     edi, [inbuf + rbx*4]
    call    encode_token
    inc     rbx
    cmp     rbx, r13
    jb      .feed

    ; ---- generation loop ---------------------------------------------------
    xor     r14, r14                ; generated count
.gen:
    call    forward                 ; -> eax = NID of best next token
    mov     rcx, [p_codes]
    mov     edi, [rcx + rax*4]      ; code32 of the selected representation
    mov     [outbuf + r14*4], edi
    inc     r14
    call    encode_token            ; MR of the selected token (+ context)
    call    control_digit           ; -> eax = 4th decimal digit
    cmp     rax, [ref_digit]
    jne     .done                   ; CHANGED -> STOP
    cmp     r14, [max_len]
    jb      .gen                    ; SAME -> CONTINUE
.done:
    ; ---- write reply ------------------------------------------------------
    lea     rsi, [outbuf]
    lea     rdx, [r14*4]
.wr:
    test    rdx, rdx
    jz      .exit0
    mov     eax, SYS_WRITE
    mov     edi, 1
    syscall
    test    rax, rax
    jle     .exit0
    add     rsi, rax
    sub     rdx, rax
    jmp     .wr
.exit0:
    xor     edi, edi
    jmp     do_exit

fail_args:   mov edi, 1
             jmp do_exit
fail_model:  mov edi, 2
             jmp do_exit
fail_prompt: mov edi, 3
do_exit:
    mov     eax, SYS_EXIT
    syscall

; -----------------------------------------------------------------------------
; encode_token(edi = code32)
;   01/02/03: decompose, decode both 16-bit blocks, outer product -> MR in x[0..15]
;   04      : update ctxA / ctxB in place (x[16..47])
; clobbers rax rcx rdx rsi rdi xmm0-xmm3
; -----------------------------------------------------------------------------
encode_token:
    mov     esi, edi
    shr     esi, 16                 ; hi16  -> Decoder 1
    movzx   edx, di                 ; lo16  -> Decoder 2
    push    rdx
    mov     edx, esi
    lea     rdi, [r1]
    call    decode16
    pop     rdx
    lea     rdi, [r2]
    call    decode16

    ; MR = R1^T . R2   (row i = R1[i] * R2)
    movups  xmm1, [r2]
    xor     ecx, ecx
.row:
    movss   xmm0, [r1 + rcx*4]
    shufps  xmm0, xmm0, 0
    mulps   xmm0, xmm1
    mov     eax, ecx
    shl     eax, 4
    movups  [x + rax], xmm0
    inc     ecx
    cmp     ecx, 4
    jb      .row

    ; contexts:  ctx = decay * ctx + MR
    movss   xmm2, [decay_a]
    shufps  xmm2, xmm2, 0
    movss   xmm3, [decay_b]
    shufps  xmm3, xmm3, 0
    xor     ecx, ecx
.ctx:
    movups  xmm0, [x + rcx]         ; MR quarter
    movups  xmm1, [x + 64 + rcx]
    mulps   xmm1, xmm2
    addps   xmm1, xmm0
    movups  [x + 64 + rcx], xmm1
    movups  xmm1, [x + 128 + rcx]
    mulps   xmm1, xmm3
    addps   xmm1, xmm0
    movups  [x + 128 + rcx], xmm1
    add     ecx, 16
    cmp     ecx, 64
    jb      .ctx
    ret

; decode16(edx = 16-bit block, rdi -> float[4]) : nibble/15, high nibble first
decode16:
    mov     ecx, 12
.l:
    mov     eax, edx
    shr     eax, cl
    and     eax, 15
    cvtsi2ss xmm0, eax
    divss   xmm0, [c15]
    movss   [rdi], xmm0
    add     rdi, 4
    sub     ecx, 4
    jns     .l
    ret

; -----------------------------------------------------------------------------
; forward() -> rax = argmax NID.   Uses x[0..47].
; -----------------------------------------------------------------------------
forward:
    ; hidden = relu(W1 x + b1)
    mov     rsi, [p_w1]
    mov     r8, [p_b1]
    lea     rdi, [hidden]
    xor     r9, r9
.hj:
    xorps   xmm0, xmm0
    xor     ecx, ecx
.hk:
    movups  xmm1, [rsi + rcx]
    movups  xmm2, [x + rcx]
    mulps   xmm1, xmm2
    addps   xmm0, xmm1
    add     ecx, 16
    cmp     ecx, IN_DIM*4
    jb      .hk
    call    hsum
    addss   xmm0, [r8 + r9*4]
    maxss   xmm0, [zero]
    movss   [rdi + r9*4], xmm0
    add     rsi, IN_DIM*4
    inc     r9
    cmp     r9, [H]
    jb      .hj

    ; logits = W2 hidden + b2 ; running argmax
    mov     rsi, [p_w2]
    mov     r8, [p_b2]
    movss   xmm3, [neginf]
    xor     r10, r10                ; best idx
    xor     r9, r9
    mov     r11, [hbytes]
.vj:
    xorps   xmm0, xmm0
    xor     ecx, ecx
.vk:
    movups  xmm1, [rsi + rcx]
    movups  xmm2, [hidden + rcx]
    mulps   xmm1, xmm2
    addps   xmm0, xmm1
    add     ecx, 16
    cmp     rcx, r11
    jb      .vk
    call    hsum
    addss   xmm0, [r8 + r9*4]
    comiss  xmm0, xmm3
    jbe     .nobest
    movaps  xmm3, xmm0
    mov     r10, r9
.nobest:
    add     rsi, r11
    inc     r9
    cmp     r9, [V]
    jb      .vj
    mov     rax, r10
    ret

; horizontal sum of xmm0 -> xmm0[0]   (SSE1 only)
hsum:
    movaps  xmm1, xmm0
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 0x55
    addss   xmm0, xmm1
    ret

; -----------------------------------------------------------------------------
; control_digit() -> rax = 4th decimal digit of the control value
;   control value = sum of the 16 MR entries of the last encoded token (FP32,
;   row-major sequential sum), scaled by 10^4 and rounded to nearest-even.
; -----------------------------------------------------------------------------
control_digit:
    xorps   xmm0, xmm0
    xor     ecx, ecx
.s:
    addss   xmm0, [x + rcx*4]
    inc     ecx
    cmp     ecx, 16
    jb      .s
    mulss   xmm0, [c10000]
    cvtss2si eax, xmm0              ; MXCSR default: round to nearest even
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    mov     eax, edx
    ret
