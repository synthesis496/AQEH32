# AQEH32: Hybrid Quantum Error-Correction & Passive-Healing Simulator

**ผู้พัฒนา / Architect:** Chutiphong Bunloed (Buriram, Thailand)  
**ORCID:** [0009-0003-4295-7521](https://orcid.org/0009-0003-4295-7521)  
**DOI:** [10.5281/Zenodo.23286311](https://doi.org/10.5281/zenodo.23286311)  
**ภาษา:** Python  
**ไลเซนส์:** GNU Affero General Public License v3.0 (ดู [`LICENSE`](LICENSE))

AQEH32 เป็นโค้ดจำลองเชิงทดลองสำหรับระบบ qudit 5 ระดับหลายไซต์ โดยรวมองค์ประกอบที่แยกกันเป็นฟ��งก์ชัน ได้แก่ charge operators, mirror operator, ตารางเวลา Fibonacci, ตัวสร้าง candidate สำหรับ decoder, jump operator และการจำลอง Lindblad แบบก้าวเวลาอย่างง่าย

> **ขอบเขตของโค้ดปัจจุบัน:** ไฟล์ที่ใช้งานคือ [`aqeh.py`](aqeh.py) ซึ่งเป็นโมดูล Python ขนาดเล็ก ไม่ใช่แพ็กเกจที่มี CLI หรือระบบจำลองครบวงจร การเรียกแต่ละชั้นต้องทำจาก Python เอง ฟังก์ชันบางส่วนไม่ได้เชื่อมต่อกันโดยอัตโนมัติ และแบบจำลองนี้ไม่ควรตีความว่าเป็นการรับประกันการแก้ไขข้อผิดพลาดควอนตัมจริง

## ความสามารถที่มีในโค้ด

- กำหนด qudit ขนาด 5 ระดับ และค่าเริ่มต้น 3 ไซต์ (Hilbert space มีมิติรวม `5**3 = 125`)
- สร้าง charge operators แบบ diagonal สองชุด และคำนวณผลรวม charge ของ error tuple
- สร้าง mirror operator `U_Fold` จากการกลับลำดับระดับของ qudit ในแต่ละไซต์
- สร้างรายการเวลา Fibonacci ที่ไม่เกินเวลาที่กำหนด
- สร้าง candidate error และกรองด้วยเงื่อนไข conservation กับ mirror
- สร้าง jump operator รวมของทุกไซต์ และจำลอง Lindblad evolution ด้วย forward Euler หนึ่งก้าวต่อช่วงเวลา
- สร้างเมทริกซ์สำหรับ `apply_correction` จาก candidate ที่ decoder เลือก

คำว่า **SO(32)-inspired** ในชื่อส่วน charge operators เป็นคำอธิบายแนวคิดในโค้ดเท่านั้น: implementation นี้มี diagonal charge operators ตามที่ระบุด้านล่าง ไม่ได้สร้างหรือจำลองพีชคณิต Lie group `SO(32)` อย่างครบถ้วน

## ข้อกำหนดและติดตั้ง

- Python 3.8 ขึ้นไป
- NumPy
- SciPy (โค้ด import `scipy.linalg.expm` แต่ใน implementation ปัจจุบันไม่มีการเรียกใช้ `expm`)

ติดตั้ง dependency:

```bash
python -m pip install numpy scipy
```

ดาวน์โหลดหรือ clone repository แล้ว import โมดูล `aqeh.py` จากไดเรกทอรีของโปรเจกต์:

```python
import aqeh
```

ไม่มีคำสั่ง CLI, `requirements.txt`, test suite หรือขั้นตอน build ที่กำหนดไว้ในโค้ดปัจจุบัน

## ค่าคงที่และขนาดระบบ

ค่าตั้งต้นใน `aqeh.py` คือ:

| ชื่อ | ค่าเริ่มต้น | ความหมาย |
|---|---:|---|
| `DIM_QUDIT` | `5` | จำนวนระดับของแต่ละ qudit |
| `N_SITES` | `3` | จำนวนไซต์ที่ฟังก์ชันหลักใช้ |
| `GAMMA` | `2.0` | อัตราที่ใช้คูณ jump operator ด้วย `sqrt(gamma)` |
| `TAU_0` | `1.0` | หน่วยเวลาพื้นฐานของตาราง Fibonacci |
| `FIB` | `[1, 2, 3, 5, 8, 13, 21, 34]` | ตัวคูณเวลาที่กำหนดไว้ล่วงหน้า |
| `MODULUS` | `5` | modulus สำหรับ conservation checks |

`total_dim(n_sites=N_SITES)` คืนค่า `DIM_QUDIT ** n_sites`; สำหรับค่าตั้งต้นได้ `125` มิติ เมทริกซ์สถานะในตัวอย่างจึงมีขนาด `125 × 125`

Charge operators ต่อหนึ่งไซต์ถูกกำหนดเป็น:

```text
Q_A_SINGLE = diag(0, 1, 2, 3, 4)
Q_B_SINGLE = diag(0, 4, 3, 2, 1)
```

## วิธีใช้งานตัวอย่าง

ตัวอย่างต่อไปเรียกฟังก์ชันที่มีอยู่จริงใน `aqeh.py` ตามลำดับ: สร้างสถานะเริ่มต้น, สร้าง jump operator, วิวัฒน์สถานะ, สร้าง candidate, ถอดรหัส syndrome และส่งผลลัพธ์เข้า `apply_correction`.

```python
import numpy as np
import aqeh

# ระบบเริ่มต้น 3 ไซต์: มิติรวม 5**3 = 125
n = aqeh.total_dim()
rho0 = np.zeros((n, n), dtype=complex)
rho0[0, 0] = 1.0

# วิวัฒน์สถานะด้วย jump operator ที่นิยามไว้ในโมดูล
L_heal = aqeh.build_L_heal()
times = np.linspace(0.0, 1.0, 101)
states = aqeh.evolve(rho0, L_heal, times)
rho_final = states[-1]

# สร้างและถอดรหัส candidate errors (ค่าเริ่มต้น max_weight=2)
decoder = aqeh.Decoder()
candidates = decoder.step3_generate_candidates(max_weight=2)
syndrome = (1, 4)
error = decoder.decode(syndrome, candidates)

# ใช้ผลลัพธ์จาก decoder กับสถานะสุดท้าย
rho_corrected = aqeh.apply_correction(rho_final, error)

print("จำนวนสถานะที่จำลอง:", len(states))
print("ผล decode:", error)
print("รูปร่างสถานะหลังแก้:", rho_corrected.shape)
```

> ตัวอย่างนี้สาธิตการเรียก API เท่านั้น ไม่ได้ยืนยันว่า `rho_corrected` เป็นสถานะควอนตัมที่ถูกต้องทางกายภาพ หรือว่า decoder กู้คืน error ที่เกิดขึ้นจริงได้

## รายละเอียด API และพฤติกรรม

### มิติระบบและการฝัง operator

- `total_dim(n_sites=N_SITES)` คืนมิติรวม `5**n_sites`.
- `embed(op, site, n_sites=N_SITES)` สร้าง operator ของระบบรวมโดยวาง `op` ไว้ที่ `site` และใช้ identity ที่ไซต์อื่น ๆ โดยใช้ Kronecker product
- `build_U_Fold()` สร้าง permutation operator ที่กลับระดับ `0 ↔ 4` และ `1 ↔ 3` (ระดับ `2` คงเดิม) สำหรับทุกไซต์ โดยใช้ `N_SITES` คงที่

### ตารางเวลา Fibonacci

`T_fibonacci(t, tau_0=TAU_0, fib=FIB)` คืน list ของเวลา `n * tau_0` เมื่อ `n` อยู่ใน `fib` และ `n * tau_0 <= t` เท่านั้น ฟังก์ชันนี้สร้างรายการเวลา ไม่ได้เรียก decoder หรือแทรกการ healing เข้าใน `evolve` โดยอัตโนมัติ

### Decoder

`Decoder(n_sites=N_SITES)` มีเมธอดดังนี้:

1. `weight(e)` นับจำนวนสมาชิกที่ไม่เป็นศูนย์ใน tuple/list
2. `delta_charge(e)` รวมค่าแนวทแยงของ `Q_A_SINGLE` และ `Q_B_SINGLE` ตามค่าของแต่ละสมาชิกใน `e`
3. `step1_compute_syndrome(s)` คืนค่า syndrome เดิมโดยไม่แปลง
4. `step2_check_conservation(syndrome)` ตรวจว่า `(dQA + dQB) % MODULUS == 0`
5. `step3_generate_candidates(max_weight=2)` สร้าง tuples จากตำแหน่งและค่าระดับ `1..4`
6. `step4_conservation_filter(candidates)` คัด candidate ที่ผลรวม charge ผ่าน modulus
7. `step5_mirror_filter(candidates)` กรองเพิ่มเติมโดยคำนวณ charge หลังแทนทุกค่า `x` ด้วย `4 - x`
8. `step6_minimum_weight(candidates)` เลือก candidate ที่มี weight ต่ำสุด
9. `decode(syndrome, candidates)` ตรวจ conservation ของ syndrome, ใช้ filters ข้างต้น และคืน candidate น้ำหนักต่ำสุด หรือ string `"FLAG_UNCORRECTABLE"`

ข้อควรทราบ: `decode` รับ candidate list เป็นอาร์กิวเมนต์แยกต่างหาก และไม่ได้เทียบค่า syndrome กับ charge ของ candidate โดยตรงหลังตรวจ conservation; ผู้เรียกต้องสร้าง candidate เองด้วย `step3_generate_candidates` หากต้องการใช้ค่าเริ่มต้น นอกจากนี้ การสร้าง candidate จากตำแหน่งซ้ำอาจทำให้ค่าที่ตำแหน่งเดิมถูกเขียนทับ และ tuple ที่ได้อาจมี effective weight ต่ำกว่ารอบที่กำลังสร้าง

### Passive-healing operator และ evolution

- `build_L_heal(gamma=GAMMA)` สร้าง jump matrix ขนาด `125 × 125` จาก single-site jump ที่มีรายการไม่เป็นศูนย์ `(0, 2)`, `(1, 3)`, `(0, 4)` แล้วรวม embedding ของแต่ละไซต์ คูณผลด้วย `sqrt(gamma)`
- `lindblad_step(rho, L, dt)` คำนวณอนุพันธ์ Lindblad หนึ่งก้าว แล้วอัปเดตด้วย forward Euler: `rho_next = rho + dt * drho`
- `evolve(rho0, L, times)` วนเรียก `lindblad_step` สำหรับแต่ละช่วง `times[i] - times[i-1]` และคืน list ของสถานะ โดยสมาชิกแรกเป็นสำเนาของ `rho0`

การอัปเดตเป็น forward Euler แบบง่าย ไม่ใช่ตัวแก้สมการเชิงตัวเลขแบบ adaptive หรือ exact exponential propagator; ผลลัพธ์อาจขึ้นกับขนาด timestep และโค้ดไม่ได้ตรวจสอบ positivity, trace preservation, รูปร่าง input หรือความถูกต้องของลำดับเวลา

### การใช้ผล decoder

`apply_correction(rho, e_star)` คืน `rho` เดิมเมื่อ `e_star == "FLAG_UNCORRECTABLE"`; กรณีอื่นคำนวณ index จาก tuple แล้วสร้างเมทริกซ์ `U` ที่มีสมาชิกไม่เป็นศูนย์สองตำแหน่ง ก่อนคืน `U @ rho @ U.conj().T`. โค้ดปัจจุบันไม่ได้ตรวจว่า `U` เป็น unitary หรือว่าผลลัพธ์เป็น correction operator ทางกายภาพที่ถูกต้อง จึงควรถือเป็น transformation เชิงทดลองตาม implementation ไม่ใช่การรับรองการแก้ไขสถานะ

## ข้อจำกัดของ implementation ปัจจุบัน

- หลายฟังก์ชันกำหนดขนาดจาก global `N_SITES=3`; แม้ `total_dim`, `embed` และ `Decoder` จะรับ `n_sites` ได้ แต่การเปลี่ยนจำนวนไซต์ไม่ได้ทำให้ทุกฟังก์ชันรองรับจำนวนไซต์ใหม่โดยอัตโนมัติ
- `build_U_Fold`, `build_L_heal` และ `apply_correction` ใช้ค่าคงที่ global สำหรับจำนวนไซต์/มิติ
- `T_fibonacci` ไม่ได้เชื่อมเข้ากับการจำลอง `evolve` หรือ decoder
- ไม่มีการสร้าง noise/error channel แยกต่างหาก, การวัด syndrome จาก `rho`, การประเมินอัตราความสำเร็จ หรือการวาดกราฟในโค้ด
- ไม่มี validation สำหรับ input และไม่มีชุดทดสอบอัตโนมัติใน repository ปัจจุบัน

## การมีส่วนร่วม

ข้อเสนอแนะและการปรับปรุงยินดีรับ โดยเฉพาะการเพิ่ม tests, ตรวจสอบคุณสมบัติทางกายภาพของ evolution/correction, ทำให้จำนวนไซต์กำหนดได้อย่างสม่ำเสมอ และเพิ่มตัวอย่างที่ตรวจผลลัพธ์ได้

ติดต่อ: synthesis496@gmail.com
