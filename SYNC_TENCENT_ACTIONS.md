# 方案 B：GitHub Actions 每日自动算完 → 零负载同步腾讯云配置指南

本方案由 **GitHub Actions 免费云端运行器**在每个港股交易日收盘后（**18:30 HKT**）自动执行 `daily_rolling_update.py`：
- 自动推导未来 4 个入通截算日（`331` / `630` / `930` / `1231`，跨年自动滚动，无需改代码）；
- 增量更新全市场行情并实时重算 2 个半年大考 + 2 个季度快通 + 历史 10 期基准；
- 通过 SSH/SCP **原子替换**到腾讯云 `/srv/ccass/data/connect/`（共约 200 KB），`ccass-app` 按文件 `mtime` **自动热加载，无需重启 Docker 容器**；
- **腾讯云 CPU / 内存额外负载 = 0**，也无需在腾讯云安装 Python。

---

## 3 分钟配置步骤

### 第 1 步：在腾讯云生成一把专用部署公钥（仅执行一次）
登录你的腾讯云服务器执行：
```bash
# 1. 确保目标目录存在且归属容器 node 用户（UID 1000）
sudo mkdir -p /srv/ccass/data/connect
sudo chown -R 1000:1000 /srv/ccass/data/connect

# 2. 生成一把无口令的专用 ed25519 密钥
ssh-keygen -t ed25519 -C "gh-actions-connect-sync" -f ~/.ssh/gh_connect_sync -N ""

# 3. 将公钥加入授权列表
cat ~/.ssh/gh_connect_sync.pub >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys

# 4. 打印私钥（完整复制，含 BEGIN / END 两行，用于下一步粘贴到 GitHub Secrets）
cat ~/.ssh/gh_connect_sync
```

### 第 2 步：在 GitHub 仓库配置 Secrets
打开仓库：`https://github.com/leibnizxu-ship-it/hk-connect-predictor/settings/secrets/actions`

点击 **New repository secret**，依次添加：

| Secret 名称 | 必填 | 示例值 | 说明 |
| :--- | :---: | :--- | :--- |
| `TENCENT_HOST` | ✅ | `1.2.3.4` 或域名 | 腾讯云公网 IP / 域名 |
| `TENCENT_SSH_KEY` | ✅ | `-----BEGIN OPENSSH PRIVATE KEY-----...` | 第 1 步打印的完整私钥 |
| `TENCENT_USER` | 可选 | `ubuntu` 或 `root` | SSH 登录用户名（默认 `root`） |
| `TENCENT_PORT` | 可选 | `22` | SSH 端口（默认 `22`） |
| `TENCENT_CONNECT_DIR` | 可选 | `/srv/ccass/data/connect` | 宿主机挂载的 CCASS 数据目录下 `connect` 路径 |

### 第 3 步：一键测试连通性
1. 打开 GitHub 仓库 → **Actions** → 左侧点击 **Daily HK Connect Rolling Forecast & Sync**；
2. 点击右上角 **Run workflow**：
   - 首次测试连通性可勾选 **`skip_fetch = true`**（约 1 分钟完成，直接验证 SSH 原子推送到腾讯云）；
   - 正式全量更新取消勾选直接运行（约 3–5 分钟）；
3. 刷新你的腾讯云网站 `/connect` 页面，顶栏会立即显示 **`生产快照 · 更新 YYYY-MM-DD HH:MM`**，且下拉菜单展示实时滚动的 4 个未来入通日（`331 / 630 / 930 / 1231`）。

---

## 安全与运维说明
- **原子替换不花屏**：推送先传至 `.staging/` 目录，再 `mv -f` 原子覆盖，容器并发读取绝不会读到半截 JSON。
- **失败保护**：即使某天东方财富/新浪接口短暂抖动，脚本也会回退保留已生成的有效快照，绝不会把生产 JSON 写空。
- **每日体检**：`ccass-tracker` 的 `ops/daily-digest.sh` 已内置 `/connect` 与 `/api/connect` 200 健康巡检及超 14 天过期提醒。
