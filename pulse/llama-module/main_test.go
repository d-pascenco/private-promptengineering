package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// Фейковый llama-server, два запуска модуля подряд: проверяем скорость по приросту счётчиков, слоты, MTP и статус down
func TestCollect(t *testing.T) {
	predicted := 1000.0
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte(`{"status":"ok"}`)) })
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer k" {
			w.WriteHeader(401)
			return
		}
		fmt.Fprintf(w, "# HELP x\nllamacpp:tokens_predicted_total %g\nllamacpp:prompt_tokens_total 0\nllamacpp:requests_processing 1\nllamacpp:requests_deferred 2\nllamacpp:spec_decode_num_draft_tokens_total %g\nllamacpp:spec_decode_num_accepted_tokens_total %g\nllamacpp:x{position=\"0\"} 5\n", predicted, predicted, predicted/2)
	})
	mux.HandleFunc("/slots", func(w http.ResponseWriter, _ *http.Request) {
		w.Write([]byte(`[{"id":0,"n_ctx":32768,"is_processing":true,"n_prompt_tokens":10,"next_token":[{"n_decoded":7}]},{"id":1,"n_ctx":32768,"is_processing":false}]`))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	dir := t.TempDir()
	key := filepath.Join(dir, "key")
	os.WriteFile(key, []byte("k\n"), 0o600)
	var in input
	in.Config.Endpoint, in.Config.KeyFile = srv.URL, key
	sp := filepath.Join(dir, "state")
	t0 := time.Now()
	collect(in, t0, sp)
	predicted += 500
	out := collect(in, t0.Add(5*time.Second), sp)
	card := out["llm"].(map[string]any)
	check := func(ok bool, what string) {
		if !ok {
			t.Fatalf("%s: %v", what, out)
		}
	}
	check(card["status"] == "ready", "status")
	check(card["gen_tps"] == 100.0, "gen_tps = 500 tok / 5 s")
	check(card["busy"] == 1.0 && card["queue"] == 2.0, "busy/queue")
	check(card["slots"] == 2, "slots count")
	check(card["mtp_accept"] == "50%", "mtp accept")
	check(len(out["slots"].([]any)) == 2, "slot rows")
	in.Config.Endpoint = "http://127.0.0.1:1"
	check(collect(in, t0, sp)["llm"].(map[string]any)["status"] == "down", "down")
}
