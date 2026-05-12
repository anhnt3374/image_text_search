# Deploy lên vast.ai

Checklist các bước thủ công. Phần tự động xem `deploy_vast.sh`.

## 1. Tạo tài khoản & nạp tiền

- Đăng ký tại https://vast.ai/, verify email.
- Vào **Billing** → nạp ~5-10 USD (chạy thử 4-8 giờ).

## 2. Thuê instance

Vào **Search** (sidebar) và set filter:

| Tiêu chí | Giá trị tối thiểu |
|---|---|
| GPU | 1× RTX 4090 / A5000 / 3090 (≥24GB VRAM) |
| Disk Space | 80 GB |
| Download / Upload speed | ≥200 Mbps (tải HF model nhanh) |
| CUDA Version | 12.4+ |
| Reliability | ≥99% |

**Template**: chọn một trong các template có sẵn Docker + NVIDIA runtime, ví dụ:
- `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime` (gọn nhất)
- `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04`
- Hoặc template mặc định của vast.ai (đã có sẵn docker).

**Quan trọng — Open ports**:

Trước khi bấm **Rent**, mở phần "Edit Image & Config" → tab **Launch Mode** = `SSH` (không phải Jupyter) → mục **Docker options** add:

```
-p 8080:8080
```

Hoặc trên web Vast bấm nút "Add Port" rồi điền `8080`. Đây là port của UI; không add thì không truy cập từ ngoài được.

Bấm **Rent**. Đợi instance chuyển từ `loading` → `running` (~30-60s).

## 3. Lấy SSH command

Vào tab **Instances** → instance vừa thuê → bấm nút **Connect** (biểu tượng terminal).

Copy chuỗi dạng:

```
ssh -p 12345 root@ssh4.vast.ai
```

Test thử trên máy local:

```bash
ssh -p 12345 root@ssh4.vast.ai 'nvidia-smi -L && docker --version'
```

Phải thấy GPU và Docker version. Nếu lỗi `Permission denied`, kiểm tra SSH key đã add vào vast.ai account chưa (**Account → SSH Keys**).

## 4. (Tùy chọn) Set HF_TOKEN

Nếu bạn lo bị HuggingFace rate-limit khi tải model:

```bash
export HF_TOKEN="hf_xxx"   # token từ https://huggingface.co/settings/tokens
```

Script sẽ tự forward sang remote.

## 5. Chạy deploy

Từ thư mục repo trên máy local:

```bash
./deploy_vast.sh "ssh -p 12345 root@ssh4.vast.ai"
```

**Mặc định không bật final rerank** (`ENABLE_FINAL_RERANK=false` trong `.env`).
Stack chạy nhẹ hơn: chỉ fg-clip-2 lên GPU, qwen-vl container không boot. UI tự
dim "First page rerank" control. Nếu cần benchmark có rerank:

```bash
echo "ENABLE_FINAL_RERANK=true" >> .env
./deploy_vast.sh "ssh -p 12345 root@ssh4.vast.ai"
```

Thời gian dự kiến lần đầu:

| Bước | Thời gian |
|---|---|
| Preflight | 5s |
| Rsync code + data | 30s-2min |
| `docker compose build` | 10-15 min |
| Pull HF models | 5-10 min |
| Index Milvus (~1.6k cliparts) | 5-15 min |
| Boot UI + smoke test | 30s |
| **Tổng** | **~25-40 min** |

Lần sau (cache đủ): ~5 phút.

### Cờ hữu ích

```bash
# Smoke test chỉ 50 ảnh (nhanh, để verify pipeline)
./deploy_vast.sh "<ssh-cmd>" --index-limit 50

# Đã deploy rồi, chỉ muốn re-index (drop + rebuild collection)
./deploy_vast.sh "<ssh-cmd>" --skip-build --rebuild-index

# Code đổi, model không đổi, không cần index lại
./deploy_vast.sh "<ssh-cmd>" --skip-index
```

## 6. Mở UI

Script in ra hướng dẫn. Cụ thể:

- Vào **Instances** → instance → bấm vào ô **IP address** (icon globe).
- Mở popup "Open Ports". Tìm dòng map cho container port `8080`. Sẽ có dạng:
  ```
  8080/tcp → <public-ip>:<random-port>
  ```
- Mở `http://<public-ip>:<random-port>` trên trình duyệt.
- Test: gõ một query (ví dụ "red mug"), kiểm tra UI trả về ảnh.

## 7. Khi xong việc

Hai lựa chọn:

**Stop** (giữ disk, ~$0.10/giờ): instance dừng, vẫn giữ images + Milvus data. Khi cần dùng lại bấm **Start**, không phải deploy lại.

**Destroy** (mất sạch, $0/giờ): xóa hoàn toàn. Lần sau phải chạy `deploy_vast.sh` lại từ đầu — nhưng vì code + `product.csv` + `florence_metadata.jsonl` vẫn ở máy local, chỉ tốn thời gian re-index (~10-15 phút). Đây là phương án "không mất data" cho usecase chạy thử.

## Troubleshooting

| Triệu chứng | Nguyên nhân thường gặp | Fix |
|---|---|---|
| `nvidia docker runtime not detected` | Template không có nvidia-container-toolkit | Destroy + chọn template khác (xem mục 2) |
| `fg-clip-2` health check fail | OOM khi load model | `ssh` vào, `docker compose logs fg-clip-2`. Nếu OOM → đổi instance GPU ≥24GB |
| `qwen-vl` log "Cannot copy out of meta tensor" | FP8 stack không đồng bộ | Sửa `qwen-vl/.env.example`: `MODEL_ID=Qwen/Qwen3-VL-2B-Instruct` (BF16). Đã là default |
| UI trả 502 / no images | Indexing chưa chạy | `ssh` vào, `cd /workspace/simple_search_tib/script && .venv/bin/python index.py --csv ../product.csv` |
| HuggingFace download chậm/lỗi 429 | Rate limit | Set `HF_TOKEN` rồi re-run với `--skip-build` |
| Rsync chậm khủng khiếp | Đang đẩy `.venv/` hoặc `__pycache__` | Đã loại trừ trong script. Nếu vẫn chậm, kiểm tra `du -sh` từng thư mục dưới repo |

## Logs hữu ích (SSH vào instance trước)

```bash
cd /workspace/simple_search_tib
docker compose ps                     # trạng thái mỗi service
docker compose logs -f ui             # UI Django
docker compose logs -f fg-clip-2      # embedding
docker compose logs -f qwen-vl        # reranker
docker compose logs --tail=200 milvus

# VRAM
nvidia-smi
watch -n 1 nvidia-smi

# Health endpoints (từ trong instance)
curl localhost:8080/api/filters/        | head
curl localhost:8080/api/images/?page=1  | head
```
