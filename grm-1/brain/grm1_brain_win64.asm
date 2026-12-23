; =============================================================================
; GRM-1 BRAIN  -  Windows x64 (NASM, kernel32 only, no C runtime)
;
;   grm1_brain.exe model.wmm [max_tokens] < prompt.u32 > reply.u32
;
; Same brain as brain/grm1_brain.asm (Linux); only the OS layer differs
; (Win32 API instead of syscalls) and all data is addressed RIP-relative.
; See the Linux file for the pipeline and the model.wmm layout.
;
; exit codes: 0 ok, 1 bad args / cannot open, 2 bad model, 3 empty prompt
; =============================================================================

bits 64
default rel

%define MODEL_MAX  (48*1024*1024)
%define IN_MAX     65536
%define OUT_MAX    8192
%define H_MAX      1024
%define IN_DIM     48

extern GetStdHandle
extern GetCommandLineA
extern CreateFileA
extern ReadFile
extern WriteFile
extern CloseHandle
extern ExitProcess

section .rodata align=16
c15:        dd 15.0
c10000:     dd 10000.0
neginf:     dd -3.0e38
zero:       dd 0.0

section .bss align=16
x:          resd IN_DIM
hidden:     resd H_MAX
r1:         resd 4
r2:         resd 4
model:      resb MODEL_MAX
inbuf:      resd IN_MAX
outbuf:     resd OUT_MAX
cmdbuf:     resb 4096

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
h_in:       resq 1
h_out:      resq 1
nio:        resq 1
path_ptr:   resq 1

section .text
global start

; -----------------------------------------------------------------------------
start:
    sub     rsp, 56                 ; 32 shadow + 3 stack args + alignment

    mov     ecx, -10                ; STD_INPUT_HANDLE
    call    GetStdHandle
    mov     [h_in], rax
    mov     ecx, -11                ; STD_OUTPUT_HANDLE
    call    GetStdHandle
    mov     [h_out], rax

    ; ---- copy + split the command line  ------------------------------------
    call    GetCommandLineA
    lea     rdi, [cmdbuf]
    mov     rsi, rax
    mov     ecx, 4095
.cp:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .cp_done
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     .cp
    mov     byte [rdi], 0
.cp_done:
    lea     rsi, [cmdbuf]
    call    next_arg                ; argv[0] (ignored)
    call    next_arg                ; argv[1] = model path
    test    rax, rax
    jz      fail_args
    mov     [path_ptr], rax
    call    next_arg                ; argv[2] = optional max_tokens
    xor     ecx, ecx                ; value
    test    rax, rax
    jz     .atoi_done
    mov     rsi, rax
.atoi:
    movzx   edx, byte [rsi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .atoi_done
    imul    rcx, rcx, 10
    add     rcx, rdx
    inc     rsi
    jmp     .atoi
.atoi_done:
    mov     r15, rcx                ; user max_tokens (0 = use model default)

    ; ---- load model.wmm ------------------------------------------------------
    mov     rcx, [path_ptr]
    mov     edx, 0x80000000         ; GENERIC_READ
    mov     r8d, 1                  ; FILE_SHARE_READ
    xor     r9d, r9d
    mov     qword [rsp+32], 3       ; OPEN_EXISTING
    mov     qword [rsp+40], 0x80    ; FILE_ATTRIBUTE_NORMAL
    mov     qword [rsp+48], 0
    call    CreateFileA
    cmp     rax, -1
    je      fail_args
    mov     r12, rax
    xor     r13, r13
.rd_model:
    mov     rcx, r12
    lea     rdx, [model]
    add     rdx, r13
    mov     r8d, MODEL_MAX
    sub     r8d, r13d
    lea     r9, [nio]
    mov     qword [rsp+32], 0
    call    ReadFile
    test    eax, eax
    jz      .rd_model_done
    mov     eax, [nio]
    test    eax, eax
    jz      .rd_model_done
    add     r13, rax
    jmp     .rd_model
.rd_model_done:
    mov     rcx, r12
    call    CloseHandle

    lea     rbx, [model]
    cmp     r13, 64
    jb      fail_model
    cmp     dword [rbx], 0x314D4D57         ; 'WMM1'
    jne     fail_model
    cmp     dword [rbx+16], IN_DIM
    jne     fail_model

    mov     eax, [rbx+8]
    mov     [V], rax
    mov     eax, [rbx+12]
    mov     [H], rax
    test    eax, 3
    jnz     fail_model
    cmp     rax, H_MAX
    ja      fail_model
    shl     rax, 2
    mov     [hbytes], rax
    mov     eax, [rbx+20]
    mov     [ref_digit], rax
    mov     eax, [rbx+32]
    mov     [max_len], rax
    mov     eax, [rbx+36]
    mov     [decay_a], eax
    mov     eax, [rbx+40]
    mov     [decay_b], eax
    test    r15, r15
    jz      .no_max
    mov     [max_len], r15
.no_max:
    cmp     qword [max_len], OUT_MAX
    jbe     .max_ok
    mov     qword [max_len], OUT_MAX
.max_ok:

    ; ---- pointers into the model blob ---------------------------------------
    lea     rax, [rbx + 64]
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
    lea     rdx, [rbx + r13]
    cmp     rax, rdx
    ja      fail_model

    ; ---- read prompt codes from stdin ---------------------------------------
    xor     r13, r13
.rd_in:
    mov     rcx, [h_in]
    lea     rdx, [inbuf]
    add     rdx, r13
    mov     r8d, IN_MAX*4
    sub     r8d, r13d
    lea     r9, [nio]
    mov     qword [rsp+32], 0
    call    ReadFile
    test    eax, eax
    jz      .rd_in_done             ; EOF / broken pipe
    mov     eax, [nio]
    test    eax, eax
    jz      .rd_in_done
    add     r13, rax
    jmp     .rd_in
.rd_in_done:
    shr     r13, 2
    jz      fail_prompt

    ; ---- feed prompt ----------------------------------------------------------
    xorps   xmm0, xmm0
    lea     rax, [x]
    movaps  [rax+64], xmm0
    movaps  [rax+80], xmm0
    movaps  [rax+96], xmm0
    movaps  [rax+112], xmm0
    movaps  [rax+128], xmm0
    movaps  [rax+144], xmm0
    movaps  [rax+160], xmm0
    movaps  [rax+176], xmm0
    xor     rbx, rbx
.feed:
    lea     rax, [inbuf]
    mov     edi, [rax + rbx*4]
    call    encode_token
    inc     rbx
    cmp     rbx, r13
    jb      .feed

    ; ---- generation loop -------------------------------------------------------
    xor     r14, r14
.gen:
    call    forward                 ; rax = NID
    mov     rcx, [p_codes]
    mov     edi, [rcx + rax*4]
    lea     rdx, [outbuf]
    mov     [rdx + r14*4], edi
    inc     r14
    call    encode_token
    call    control_digit
    cmp     rax, [ref_digit]
    jne     .done                   ; 4th decimal changed -> STOP
    cmp     r14, [max_len]
    jb      .gen                    ; same -> CONTINUE
.done:
    lea     rsi, [outbuf]
    lea     rbx, [r14*4]            ; bytes left
.wr:
    test    rbx, rbx
    jz      .exit0
    mov     rcx, [h_out]
    mov     rdx, rsi
    mov     r8d, ebx
    lea     r9, [nio]
    mov     qword [rsp+32], 0
    call    WriteFile
    test    eax, eax
    jz      .exit0
    mov     eax, [nio]
    test    eax, eax
    jz      .exit0
    add     rsi, rax
    sub     rbx, rax
    jmp     .wr
.exit0:
    xor     ecx, ecx
    jmp     do_exit

fail_args:   mov ecx, 1
             jmp do_exit
fail_model:  mov ecx, 2
             jmp do_exit
fail_prompt: mov ecx, 3
do_exit:
    call    ExitProcess

; next_arg: rsi = cursor in cmdbuf.  returns rax = NUL-terminated arg (0 if none)
next_arg:
.skip:
    mov     al, [rsi]
    cmp     al, ' '
    je      .adv
    cmp     al, 9
    jne     .go
.adv:
    inc     rsi
    jmp     .skip
.go:
    test    al, al
    jz      .none
    cmp     al, '"'
    jne     .plain
    inc     rsi
    mov     rax, rsi
.q:
    mov     cl, [rsi]
    test    cl, cl
    jz      .end
    cmp     cl, '"'
    je      .stop
    inc     rsi
    jmp     .q
.plain:
    mov     rax, rsi
.p:
    mov     cl, [rsi]
    test    cl, cl
    jz      .end
    cmp     cl, ' '
    je      .stop
    inc     rsi
    jmp     .p
.stop:
    mov     byte [rsi], 0
    inc     rsi
.end:
    ret
.none:
    xor     eax, eax
    ret

; -----------------------------------------------------------------------------
; encode_token(edi = code32): block split, decoders, outer product, context.
; clobbers rax rcx rdx rsi rdi r10 xmm0-3
; -----------------------------------------------------------------------------
encode_token:
    mov     esi, edi
    shr     esi, 16                 ; hi16 -> Decoder 1
    movzx   edx, di                 ; lo16 -> Decoder 2
    push    rdx
    mov     edx, esi
    lea     rdi, [r1]
    call    decode16
    pop     rdx
    lea     rdi, [r2]
    call    decode16

    lea     r10, [x]
    lea     rax, [r1]
    movups  xmm1, [r2]
    xor     ecx, ecx
.row:                               ; MR row i = R1[i] * R2
    movss   xmm0, [rax + rcx*4]
    shufps  xmm0, xmm0, 0
    mulps   xmm0, xmm1
    mov     edx, ecx
    shl     edx, 4
    movups  [r10 + rdx], xmm0
    inc     ecx
    cmp     ecx, 4
    jb      .row

    movss   xmm2, [decay_a]
    shufps  xmm2, xmm2, 0
    movss   xmm3, [decay_b]
    shufps  xmm3, xmm3, 0
    xor     ecx, ecx
.ctx:                               ; ctx = decay * ctx + MR
    movups  xmm0, [r10 + rcx]
    movups  xmm1, [r10 + 64 + rcx]
    mulps   xmm1, xmm2
    addps   xmm1, xmm0
    movups  [r10 + 64 + rcx], xmm1
    movups  xmm1, [r10 + 128 + rcx]
    mulps   xmm1, xmm3
    addps   xmm1, xmm0
    movups  [r10 + 128 + rcx], xmm1
    add     ecx, 16
    cmp     ecx, 64
    jb      .ctx
    ret

decode16:                           ; edx = block, rdi -> float[4]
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
; forward() -> rax = argmax NID
; -----------------------------------------------------------------------------
forward:
    mov     rsi, [p_w1]
    mov     r8, [p_b1]
    lea     rdi, [hidden]
    lea     rdx, [x]
    xor     r9, r9
.hj:
    xorps   xmm0, xmm0
    xor     ecx, ecx
.hk:
    movups  xmm1, [rsi + rcx]
    movups  xmm2, [rdx + rcx]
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

    mov     rsi, [p_w2]
    mov     r8, [p_b2]
    lea     rdi, [hidden]
    movss   xmm3, [neginf]
    xor     r10, r10
    xor     r9, r9
    mov     r11, [hbytes]
.vj:
    xorps   xmm0, xmm0
    xor     ecx, ecx
.vk:
    movups  xmm1, [rsi + rcx]
    movups  xmm2, [rdi + rcx]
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

hsum:
    movaps  xmm1, xmm0
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 0x55
    addss   xmm0, xmm1
    ret

; control_digit() -> rax = 4th decimal digit of sum(MR) (FP32, row-major)
control_digit:
    lea     rdx, [x]
    xorps   xmm0, xmm0
    xor     ecx, ecx
.s:
    addss   xmm0, [rdx + rcx*4]
    inc     ecx
    cmp     ecx, 16
    jb      .s
    mulss   xmm0, [c10000]
    cvtss2si eax, xmm0              ; round to nearest even (default MXCSR)
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    mov     eax, edx
    ret
