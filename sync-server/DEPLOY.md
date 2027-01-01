# race-sync-go 部署说明（阿里云）

Go 静态二进制，单进程双通道：WS 监听 127.0.0.1:19840（nginx 反代 wss://tuziki.com/race-ws），
WebTransport 监听 UDP 0.0.0.0:443（https://tuziki.com/race，证书复用 /etc/nginx/ssl/tuziki.com.pem/.key）。
无 glibc/Node 依赖，Ubuntu 20.04 直接跑。WT 启动失败只降级 WT，WS 不受影响。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| RACE_SYNC_PORT | 19840 | WS/health TCP 端口 |
| WT_ENABLE | (开) | 设 0 关闭 WT，纯 WS |
| WT_PORT | 443 | WT UDP 端口（安全组需放行 UDP 443） |
| WT_CERT / WT_KEY | /etc/nginx/ssl/tuziki.com.pem/.key | 证书路径 |

注意：监听 UDP 443 需要 root 或 CAP_NET_BIND_SERVICE。PM2 以 root 跑可直接绑；
systemd 需加 AmbientCapabilities=CAP_NET_BIND_SERVICE。

## 部署步骤

```bash
# 1. 上传二进制
scp race-sync-go root@<server>:/opt/race-sync/race-sync-go
ssh root@<server> 'chmod +x /opt/race-sync/race-sync-go'

# 2. 停 Node 版
pm2 stop race-sync

# 3a. PM2 启动 Go 版（沿用原进程名便于管理）
pm2 delete race-sync
pm2 start /opt/race-sync/race-sync-go --name race-sync --max-memory-restart 300M
pm2 save

# 3b. 或 systemd
cat > /etc/systemd/system/race-sync.service <<'EOF'
[Unit]
Description=race sync (ws+webtransport)
After=network.target
[Service]
ExecStart=/opt/race-sync/race-sync-go
Restart=always
RestartSec=2
AmbientCapabilities=CAP_NET_BIND_SERVICE
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload && systemctl enable --now race-sync

# 4. 验证
curl -s https://tuziki.com/race-ws/health   # {"ok":true,...}
pm2 logs race-sync --lines 20               # 应有 [wt] WebTransport listening udp://0.0.0.0:443/race
# 浏览器打开 https://tuziki.com/race/ 进房间，控制台确认 WT ready；
# Safari/关 UDP 时应自动回退 WS 照常玩。
```

证书续期后需重启进程加载新证书：`pm2 restart race-sync`（跟 nginx reload 一起做）。

## 回滚（恢复 Node 版）

```bash
pm2 delete race-sync            # 或 systemctl stop race-sync
cd /opt/race-sync && pm2 start server.js --name race-sync --max-memory-restart 200M
pm2 save
curl -s https://tuziki.com/race-ws/health
```

只想关 WT 不回滚：`WT_ENABLE=0 pm2 restart race-sync --update-env`。
