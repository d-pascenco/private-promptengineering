// Pulse-модуль (протокол v1) для llama-server: слоты, очередь, ток/с, MTP.
// Агент раз в ~5 с запускает процесс, даёт JSON в stdin, ждёт ровно один JSON в stdout (лимит 5 с).
// Процесс короткоживущий, поэтому скорость считаем по счётчикам /metrics между запусками (состояние в /tmp).
// Ключ API не хранится в Pulse: читаем из файла, смонтированного в под агента (k8s/pulse.yaml).
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

type input struct {
	Config struct {
		Endpoint string `json:"endpoint"`
		KeyFile  string `json:"key_file"`
	} `json:"config"`
}

type state struct {
	At       time.Time          `json:"at"`
	Counters map[string]float64 `json:"counters"`
}

// Функция get - HTTP/1.0 GET на голом net: без net/http бинарник ~1.5 МБ вместо 6, а агент Pulse должен скачать его
// и запустить за общие 5 с (на плохом канале 6 МБ не успевали). Только http:// - llama-server внутри кластера.
func get(rawURL, key string) ([]byte, int, error) {
	u, err := url.Parse(rawURL)
	if err != nil || u.Scheme != "http" {
		return nil, 0, fmt.Errorf("bad url %q", rawURL)
	}
	host := u.Host
	if u.Port() == "" {
		host += ":80"
	}
	conn, err := net.DialTimeout("tcp", host, 2*time.Second)
	if err != nil {
		return nil, 0, err
	}
	defer conn.Close()
	conn.SetDeadline(time.Now().Add(2 * time.Second))
	auth := ""
	if key != "" {
		auth = "Authorization: Bearer " + key + "\r\n"
	}
	fmt.Fprintf(conn, "GET %s HTTP/1.0\r\nHost: %s\r\n%sConnection: close\r\n\r\n", u.RequestURI(), u.Host, auth)
	raw, err := io.ReadAll(io.LimitReader(conn, 4<<20))
	if err != nil {
		return nil, 0, err
	}
	head, body, ok := bytes.Cut(raw, []byte("\r\n\r\n"))
	f := strings.Fields(string(head))
	if !ok || len(f) < 2 {
		return nil, 0, fmt.Errorf("bad response")
	}
	code, _ := strconv.Atoi(f[1])
	return body, code, nil
}

// Разбор строк "llamacpp:name value" без меток (строки с метками пропускаем, они тут не нужны).
func parseMetrics(b []byte) map[string]float64 {
	m := map[string]float64{}
	sc := bufio.NewScanner(strings.NewReader(string(b)))
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) != 2 || strings.HasPrefix(f[0], "#") || strings.Contains(f[0], "{") {
			continue
		}
		if v, err := strconv.ParseFloat(f[1], 64); err == nil {
			m[strings.TrimPrefix(f[0], "llamacpp:")] = v
		}
	}
	return m
}

func round(v float64) float64 { return float64(int64(v*10+0.5)) / 10 }

func collect(in input, now time.Time, statePath string) map[string]any {
	ep := strings.TrimRight(in.Config.Endpoint, "/")
	key := ""
	if b, err := os.ReadFile(in.Config.KeyFile); err == nil {
		key = strings.TrimSpace(string(b))
	}
	card := map[string]any{"status": "down", "busy": 0, "slots": 0, "queue": 0, "gen_tps": 0.0, "prompt_tps": 0.0, "mtp_accept": "-"}
	out := map[string]any{"llm": card, "speed": map[string]float64{"generation": 0, "prompt": 0},
		"load": map[string]float64{"busy": 0, "queue": 0}, "slots": []any{}}

	if _, code, err := get(ep+"/health", ""); err != nil {
		return out // Сервер не отвечает (модель погашена или нода еще грузится)
	} else if code == 503 {
		card["status"] = "loading"
		return out
	}
	card["status"] = "ready"

	mb, _, err := get(ep+"/metrics", key)
	if err != nil {
		return out
	}
	m := parseMetrics(mb)
	busy, queue := m["requests_processing"], m["requests_deferred"]
	card["busy"], card["queue"] = busy, queue
	out["load"] = map[string]float64{"busy": busy, "queue": queue}

	// Скорость считаем как прирост счётчиков с прошлого запуска; после рестарта сервера счётчик падает -> берём 0
	cur := state{At: now, Counters: map[string]float64{}}
	for _, k := range []string{"tokens_predicted_total", "prompt_tokens_total", "spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total"} {
		cur.Counters[k] = m[k]
	}
	var prev state
	if b, err := os.ReadFile(statePath); err == nil && json.Unmarshal(b, &prev) == nil && prev.Counters != nil {
		if dt := now.Sub(prev.At).Seconds(); dt > 0 && dt < 120 {
			d := func(k string) float64 { return max(cur.Counters[k]-prev.Counters[k], 0) }
			gen, prompt := round(d("tokens_predicted_total")/dt), round(d("prompt_tokens_total")/dt)
			card["gen_tps"], card["prompt_tps"] = gen, prompt
			out["speed"] = map[string]float64{"generation": gen, "prompt": prompt}
			if dr := d("spec_decode_num_draft_tokens_total"); dr > 0 {
				card["mtp_accept"] = fmt.Sprintf("%.0f%%", 100*d("spec_decode_num_accepted_tokens_total")/dr)
			}
		}
	}
	if b, err := json.Marshal(cur); err == nil {
		_ = os.WriteFile(statePath, b, 0o600)
	}

	if sb, _, err := get(ep+"/slots", key); err == nil {
		var slots []struct {
			ID           int  `json:"id"`
			NCtx         int  `json:"n_ctx"`
			IsProcessing bool `json:"is_processing"`
			NPrompt      int  `json:"n_prompt_tokens"`
			Next         []struct {
				NDecoded int `json:"n_decoded"`
			} `json:"next_token"`
		}
		if json.Unmarshal(sb, &slots) == nil {
			rows := []any{}
			for _, s := range slots {
				st, dec := "idle", 0
				if s.IsProcessing {
					st = "busy"
				}
				if len(s.Next) > 0 {
					dec = s.Next[0].NDecoded
				}
				rows = append(rows, map[string]any{"slot": s.ID, "state": st, "prompt": s.NPrompt, "decoded": dec, "ctx": s.NCtx})
			}
			card["slots"] = len(slots)
			out["slots"] = rows
		}
	}
	return out
}

func main() {
	var in input
	if err := json.NewDecoder(os.Stdin).Decode(&in); err != nil {
		fmt.Fprintln(os.Stderr, "bad input:", err)
		os.Exit(1)
	}
	if in.Config.Endpoint == "" {
		in.Config.Endpoint = "http://llm.default.svc:8080"
	}
	if in.Config.KeyFile == "" {
		in.Config.KeyFile = "/etc/llm-key/key"
	}
	_ = json.NewEncoder(os.Stdout).Encode(collect(in, time.Now(), filepath.Join(os.TempDir(), "pulse-llama-state.json")))
}

