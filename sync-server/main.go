// 多人赛车实时同步服务（Go 版，WebSocket + WebTransport 双通道单进程）
//
// WS:  wss://tuziki.com/race-ws?room=&name=（nginx 反代到 127.0.0.1:19840）
// WT:  https://tuziki.com/race（UDP 443 直连，datagram 二进制 state/snapshot）
// WT 失败只降级 WT，不影响 WS。WT_ENABLE=0 关闭 WT。
package main

import (
	"context"
	"crypto/tls"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"net"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/quic-go/quic-go"
	"github.com/quic-go/quic-go/http3"
	"github.com/quic-go/webtransport-go"
)

const maxPerRoom = 16

var colors = []string{"#ff6b5e", "#ffd166", "#4da653", "#4dabf7", "#c39bd3", "#ff8fab", "#ffa94d", "#63e6be",
	"#748ffc", "#f783ac", "#a9e34b", "#3bc9db", "#e599f7", "#ffc078", "#69db7c", "#91a7ff"}

var cars = []string{"simon", "seal", "han", "qin", "song", "yuan", "seagull", "fangchengbao"}

var hexColorRe = regexp.MustCompile(`^#[0-9a-fA-F]{6}$`)

type Player struct {
	ID       int64
	Name     string
	Color    string
	X, Y, Z  float64
	Heading  float64
	Speed    float64
	Lap      int
	Progress float64
	Car      string
	Flags    uint16
	Ready    bool

	ws      *websocket.Conn
	wsMu    sync.Mutex
	alive   bool
	msgCnt  int
	msgWin  time.Time
	wtSess  *webtransport.Session
	wtLast  time.Time
	wtSeq   uint32
	wtSeqOK bool
}

type publicPlayer struct {
	ID       int64   `json:"id"`
	Name     string  `json:"name"`
	Color    string  `json:"color"`
	X        float64 `json:"x"`
	Y        float64 `json:"y"`
	Z        float64 `json:"z"`
	Heading  float64 `json:"heading"`
	Speed    float64 `json:"speed"`
	Lap      int     `json:"lap"`
	Progress float64 `json:"progress"`
	Car      string  `json:"car"`
	Ready    bool    `json:"ready"`
	Flags    uint16  `json:"flags"`
}

func (p *Player) public() publicPlayer {
	return publicPlayer{p.ID, p.Name, p.Color, p.X, p.Y, p.Z, p.Heading, p.Speed, p.Lap, p.Progress, p.Car, p.Ready, p.Flags}
}

type Hub struct {
	mu     sync.Mutex
	rooms  map[string]map[int64]*Player
	nextID int64
	wtSeq  uint32
}

func (h *Hub) roomPlayers(room string) []*Player {
	h.mu.Lock()
	defer h.mu.Unlock()
	var out []*Player
	for _, p := range h.rooms[room] {
		out = append(out, p)
	}
	return out
}

func (h *Hub) broadcast(room string, msg any, exceptID int64) {
	data, _ := json.Marshal(msg)
	for _, p := range h.roomPlayers(room) {
		if p.ID == exceptID || p.ws == nil {
			continue
		}
		p.wsMu.Lock()
		p.ws.SetWriteDeadline(time.Now().Add(5 * time.Second))
		p.ws.WriteMessage(websocket.TextMessage, data)
		p.wsMu.Unlock()
	}
}

var hub = &Hub{rooms: map[string]map[int64]*Player{}}

var upgrader = websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return true }}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) > n {
		return string(r[:n])
	}
	return s
}

type inbound struct {
	T        string   `json:"t"`
	X        *float64 `json:"x"`
	Y        *float64 `json:"y"`
	Z        *float64 `json:"z"`
	Heading  *float64 `json:"heading"`
	Speed    *float64 `json:"speed"`
	Progress *float64 `json:"progress"`
	Lap      *int     `json:"lap"`
	Car      string   `json:"car"`
	Color    string   `json:"color"`
	E        string   `json:"e"`
	Ready    *bool    `json:"ready"`
	Map      string   `json:"map"`
	Flags    *uint16  `json:"flags"`
}

func setFinite(dst *float64, v *float64) {
	if v != nil && !math.IsNaN(*v) && !math.IsInf(*v, 0) {
		*dst = *v
	}
}


// isHost 判断玩家是否为房主（房间内最小 ID）
func (h *Hub) isHost(roomName string, id int64) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	for pid := range h.rooms[roomName] {
		if pid < id {
			return false
		}
	}
	return true
}

func handleWS(w http.ResponseWriter, r *http.Request) {
	roomName := truncate(r.URL.Query().Get("room"), 32)
	if roomName == "" {
		roomName = "public"
	}
	name := truncate(r.URL.Query().Get("name"), 16)
	if name == "" {
		name = "玩家"
	}
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}

	hub.mu.Lock()
	room := hub.rooms[roomName]
	if room == nil {
		room = map[int64]*Player{}
		hub.rooms[roomName] = room
	}
	if len(room) >= maxPerRoom {
		hub.mu.Unlock()
		conn.WriteJSON(map[string]any{"t": "error", "message": fmt.Sprintf("房间已满（最多 %d 人）", maxPerRoom)})
		conn.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(4001, "room full"))
		conn.Close()
		return
	}
	hub.nextID++
	id := hub.nextID
	p := &Player{
		ID: id, Name: name, ws: conn, alive: true,
		Color: colors[(id-1)%int64(len(colors))],
		Z:     30, Lap: 1, Car: "simon", msgWin: time.Now(),
	}
	room[id] = p
	var players []publicPlayer
	for _, q := range room {
		players = append(players, q.public())
	}
	hub.mu.Unlock()

	p.wsMu.Lock()
	conn.WriteJSON(map[string]any{"t": "welcome", "id": id, "color": p.Color, "room": roomName, "players": players})
	p.wsMu.Unlock()
	hub.broadcast(roomName, map[string]any{"t": "join", "player": p.public()}, id)

	conn.SetPongHandler(func(string) error {
		hub.mu.Lock()
		p.alive = true
		hub.mu.Unlock()
		return nil
	})

	defer func() {
		hub.mu.Lock()
		if rm := hub.rooms[roomName]; rm != nil {
			delete(rm, id)
			if len(rm) == 0 {
				delete(hub.rooms, roomName)
			}
		}
		hub.mu.Unlock()
		hub.broadcast(roomName, map[string]any{"t": "leave", "id": id}, id)
		conn.Close()
	}()

	for {
		_, raw, err := conn.ReadMessage()
		if err != nil {
			return
		}
		now := time.Now()
		hub.mu.Lock()
		if now.Sub(p.msgWin) > time.Second {
			p.msgWin = now
			p.msgCnt = 0
		}
		p.msgCnt++
		over := p.msgCnt > 60
		hub.mu.Unlock()
		if over {
			continue
		}
		var m inbound
		if json.Unmarshal(raw, &m) != nil {
			continue
		}
		switch m.T {
		case "state":
			hub.mu.Lock()
			setFinite(&p.X, m.X)
			setFinite(&p.Y, m.Y)
			setFinite(&p.Z, m.Z)
			setFinite(&p.Heading, m.Heading)
			setFinite(&p.Speed, m.Speed)
			setFinite(&p.Progress, m.Progress)
			if m.Lap != nil {
				p.Lap = *m.Lap
			}
			if m.Car != "" {
				p.Car = truncate(m.Car, 24)
			}
			if hexColorRe.MatchString(m.Color) {
				p.Color = m.Color
			}
			if m.Flags != nil {
				p.Flags = *m.Flags
			}
			hub.mu.Unlock()
		case "emote":
			if m.E != "" {
				hub.broadcast(roomName, map[string]any{"t": "emote", "id": id, "e": truncate(m.E, 8)}, id)
			}
		case "ready":
			if m.Ready != nil {
				hub.mu.Lock()
				p.Ready = *m.Ready
				hub.mu.Unlock()
				hub.broadcast(roomName, map[string]any{"t": "ready", "id": id, "ready": *m.Ready}, -1)
			}
		case "map":
			if m.Map != "" && hub.isHost(roomName, id) {
				hub.broadcast(roomName, map[string]any{"t": "map", "id": id, "map": truncate(m.Map, 24)}, -1)
			}
		case "start":
			hub.mu.Lock()
			for _, rp := range hub.rooms[roomName] {
				rp.Ready = false
			}
			hub.mu.Unlock()
			hub.broadcast(roomName, map[string]any{"t": "start", "id": id, "ts": time.Now().UnixMilli(), "map": truncate(m.Map, 24)}, -1)
		case "horn":
			hub.broadcast(roomName, map[string]any{"t": "horn", "id": id}, id)
		}
	}
}

func hexToRGB(hex string) (byte, byte, byte) {
	if !hexColorRe.MatchString(hex) {
		return 255, 107, 94
	}
	n, _ := strconv.ParseUint(hex[1:], 16, 32)
	return byte(n >> 16), byte(n >> 8), byte(n)
}

func buildSnapshotBinary(players []*Player, seq uint32) []byte {
	buf := make([]byte, 7+len(players)*35)
	buf[0] = 0x02
	binary.LittleEndian.PutUint32(buf[1:], seq)
	binary.LittleEndian.PutUint16(buf[5:], uint16(len(players)))
	for i, p := range players {
		o := 7 + i*35
		binary.LittleEndian.PutUint32(buf[o:], uint32(p.ID))
		putF := func(off int, v float64) {
			binary.LittleEndian.PutUint32(buf[o+off:], math.Float32bits(float32(v)))
		}
		putF(4, p.X)
		putF(8, p.Y)
		putF(12, p.Z)
		putF(16, p.Heading)
		putF(20, p.Speed)
		lap := p.Lap
		if lap > 255 {
			lap = 255
		}
		if lap < 0 {
			lap = 0
		}
		buf[o+24] = byte(lap)
		putF(25, p.Progress)
		ci := 0
		for j, c := range cars {
			if c == p.Car {
				ci = j
			}
		}
		buf[o+29] = byte(ci)
		r, g, b := hexToRGB(p.Color)
		buf[o+30], buf[o+31], buf[o+32] = r, g, b
		binary.LittleEndian.PutUint16(buf[o+33:], p.Flags)
	}
	return buf
}

// 30Hz tick：WT 玩家收二进制 snapshot，WS-only 收 JSON snapshot
func tickLoop() {
	t := time.NewTicker(16 * time.Millisecond)
	for range t.C {
		hub.mu.Lock()
		rooms := make(map[string][]*Player, len(hub.rooms))
		for name, room := range hub.rooms {
			for _, p := range room {
				rooms[name] = append(rooms[name], p)
			}
		}
		hub.wtSeq++
		seq := hub.wtSeq
		hub.mu.Unlock()

		for name, players := range rooms {
			// 单人房间不广播 snapshot：联机大于 1 人才同步，避免占博客 3M 带宽
			if len(players) < 2 {
				continue
			}
			var bin []byte
			var pubs []publicPlayer
			now := time.Now()
			for _, p := range players {
				if p.wtSess != nil && now.Sub(p.wtLast) < 5*time.Second {
					if bin == nil {
						bin = buildSnapshotBinary(players, seq)
					}
					if err := p.wtSess.SendDatagram(bin); err != nil {
						hub.mu.Lock()
						p.wtSess = nil
						hub.mu.Unlock()
					}
				} else if p.ws != nil {
					if pubs == nil {
						for _, q := range players {
							pubs = append(pubs, q.public())
						}
					}
					data, _ := json.Marshal(map[string]any{"t": "snapshot", "ts": now.UnixMilli(), "players": pubs})
					p.wsMu.Lock()
					p.ws.SetWriteDeadline(now.Add(5 * time.Second))
					p.ws.WriteMessage(websocket.TextMessage, data)
					p.wsMu.Unlock()
				}
			}
			_ = name
		}
	}
}

// 心跳：30s ping，超时断开
func heartbeatLoop() {
	t := time.NewTicker(30 * time.Second)
	for range t.C {
		hub.mu.Lock()
		var all []*Player
		for _, room := range hub.rooms {
			for _, p := range room {
				all = append(all, p)
			}
		}
		hub.mu.Unlock()
		for _, p := range all {
			if p.ws == nil {
				continue
			}
			hub.mu.Lock()
			alive := p.alive
			p.alive = false
			hub.mu.Unlock()
			if !alive {
				p.ws.Close()
				continue
			}
			p.wsMu.Lock()
			p.ws.WriteControl(websocket.PingMessage, nil, time.Now().Add(5*time.Second))
			p.wsMu.Unlock()
		}
	}
}

func handleWTSession(sess *webtransport.Session) {
	var player *Player
	defer func() {
		if player != nil {
			hub.mu.Lock()
			if player.wtSess == sess {
				player.wtSess = nil
			}
			hub.mu.Unlock()
		}
	}()
	for {
		buf, err := sess.ReceiveDatagram(context.Background())
		if err != nil || len(buf) == 0 {
			if err != nil {
				return
			}
			continue
		}
		switch buf[0] {
		case 0x00: // hello {room, playerId}
			var hello struct {
				Room     string `json:"room"`
				PlayerID int64  `json:"playerId"`
			}
			if json.Unmarshal(buf[1:], &hello) == nil {
				hub.mu.Lock()
				if room := hub.rooms[truncate(hello.Room, 32)]; room != nil {
					if p := room[hello.PlayerID]; p != nil {
						player = p
						p.wtSess = sess
					log.Printf("[wt] bound player=%d room=%s", p.ID, hello.Room)
						p.wtLast = time.Now()
						p.wtSeqOK = false
					}
				}
				hub.mu.Unlock()
			}
		case 0xff: // echo
			sess.SendDatagram(buf)
		case 0x01: // state 36B
			if player == nil || len(buf) < 36 {
				continue
			}
			seq := binary.LittleEndian.Uint32(buf[1:])
			hub.mu.Lock()
			if player.wtSeqOK && seq <= player.wtSeq && player.wtSeq-seq < 1000000 {
				hub.mu.Unlock()
				continue
			}
			player.wtSeq, player.wtSeqOK = seq, true
			getF := func(off int) float64 {
				return float64(math.Float32frombits(binary.LittleEndian.Uint32(buf[off:])))
			}
			player.X, player.Y, player.Z = getF(5), getF(9), getF(13)
			player.Heading, player.Speed = getF(17), getF(21)
			player.Lap = int(buf[25])
			player.Progress = getF(26)
			if ci := int(buf[30]); ci < len(cars) {
				player.Car = cars[ci]
			}
			player.Color = fmt.Sprintf("#%02x%02x%02x", buf[31], buf[32], buf[33])
			player.Flags = binary.LittleEndian.Uint16(buf[34:])
			player.wtLast = time.Now()
			hub.mu.Unlock()
		}
	}
}

func startWebTransport() {
	if os.Getenv("WT_ENABLE") == "0" {
		log.Println("[wt] disabled by WT_ENABLE=0")
		return
	}
	port := os.Getenv("WT_PORT")
	if port == "" {
		port = "443"
	}
	certFile := os.Getenv("WT_CERT")
	if certFile == "" {
		certFile = "/etc/nginx/ssl/tuziki.com.pem"
	}
	keyFile := os.Getenv("WT_KEY")
	if keyFile == "" {
		keyFile = "/etc/nginx/ssl/tuziki.com.key"
	}
	cert, err := tls.LoadX509KeyPair(certFile, keyFile)
	if err != nil {
		log.Printf("[wt] disabled: load cert: %v", err)
		return
	}
	mux := http.NewServeMux()
	wt := &webtransport.Server{
		H3: &http3.Server{
			Addr:      "0.0.0.0:" + port,
			Handler:   mux,
			TLSConfig: http3.ConfigureTLSConfig(&tls.Config{Certificates: []tls.Certificate{cert}}),
			QUICConfig: &quic.Config{
				EnableDatagrams: true,
				EnableStreamResetPartialDelivery: true,
				MaxIdleTimeout:  30 * time.Second,
			},
		},
		CheckOrigin: func(r *http.Request) bool { return true },
	}
	mux.HandleFunc("/race", func(w http.ResponseWriter, r *http.Request) {
		sess, err := wt.Upgrade(w, r)
		if err != nil {
			log.Printf("[wt] upgrade: %v", err)
			return
		}
		handleWTSession(sess)
	})
	udpAddr, err := net.ResolveUDPAddr("udp", "0.0.0.0:"+port)
	if err != nil {
		log.Printf("[wt] disabled: %v", err)
		return
	}
	conn, err := net.ListenUDP("udp", udpAddr)
	if err != nil {
		log.Printf("[wt] disabled: listen udp %s: %v", port, err)
		return
	}
	log.Printf("[wt] WebTransport listening udp://0.0.0.0:%s/race", port)
	if err := wt.Serve(conn); err != nil {
		log.Printf("[wt] serve error (WS unaffected): %v", err)
	}
}

func main() {
	port := os.Getenv("RACE_SYNC_PORT")
	if port == "" {
		port = "19840"
	}
	mux := http.NewServeMux()
	health := func(w http.ResponseWriter, r *http.Request) {
		hub.mu.Lock()
		players := 0
		for _, room := range hub.rooms {
			players += len(room)
		}
		rooms := len(hub.rooms)
		hub.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{"ok": true, "rooms": rooms, "players": players})
	}
	mux.HandleFunc("/health", health)
	mux.HandleFunc("/race-ws/health", health)
	mux.HandleFunc("/", handleWS)

	go tickLoop()
	go heartbeatLoop()
	go startWebTransport()

	log.Printf("race-sync-go listening on 127.0.0.1:%s, max %d/room", port, maxPerRoom)
	log.Fatal(http.ListenAndServe("127.0.0.1:"+port, mux))
}
