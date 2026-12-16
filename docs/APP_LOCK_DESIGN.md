# App lock — plan, design and critique

## 1. Goal
Let the owner require a **passcode**, a **password** or a **numpad pattern** before anyone can open Model Breeder, and manage it
from **Settings → Security**. The pattern is drawn on a 3×3 grid laid out and numbered like a numeric keypad
(`7 8 9 / 4 5 6 / 1 2 3`); the secret is the ordered list of digits, so it can also be typed on a real numpad.

Non-goals: user accounts, multi-user roles, protecting files from someone who can already read the disk.

## 2. Threat model
| Threat | Handled by |
|---|---|
| Someone opens the URL (LAN `--listen`, Colab/Gradio share link, shared PC) | Server-side gate: no valid session cookie → no app, no API |
| Bypassing a client-side overlay with dev-tools or calling the API directly | There is no overlay to bypass: an ASGI middleware refuses every HTTP and WebSocket request except the lock endpoints |
| Guessing the secret | scrypt-hashed secret, constant-time compare, escalating lock-out (5 misses → 30 s, doubling, capped at 1 h) |
| Reading the secret from disk | Only a salted scrypt hash is stored (`security.json`, mode 0600), never the secret |
| Stolen/left-open session | Session lives 12 h at most; Lock button; optional idle auto-lock; changing or disabling the lock needs the current secret again |
| Cross-site forged requests | Verify/logout need `Content-Type: application/json` plus a custom header (browsers cannot send those cross-site without a pre-flight); cookie is `HttpOnly; SameSite=Lax` |
| Locking yourself out | `python app.py --reset-lock` (or env `MODEL_BREEDER_RESET_LOCK=1`) deletes the lock file — requires access to the machine/notebook |

Honest limits: a 4-digit passcode or a short pattern has few combinations (10 000 / ≈ 390 000); the lock-out makes online guessing
slow, but for an internet-facing share link use a password (or `--auth`). Behind a tunnel every visitor can share one IP, so a
stranger who keeps failing can delay the owner's login (never bypass it). Traffic is only encrypted if the link is HTTPS
(Gradio share links are; plain `--listen` is not).

## 3. Architecture
```
browser ──► LockGate (ASGI middleware, installed once at launch via app_kwargs)
              ├─ /mb-lock/status   GET   public: {enabled, method, idle_minutes, authed}
              ├─ /mb-lock/verify   POST  secret → Set-Cookie mb_session   (rate limited)
              ├─ /mb-lock/logout   POST  revoke session
              ├─ valid session? ──► Gradio app (unchanged)
              └─ otherwise ──► browser page request: self-contained lock page (200, no-store)
                               API / XHR / SSE: 401 JSON      WebSocket: closed
AppLock (security.py)  — config file, scrypt, sessions, rate limiter; pure Python, no Gradio import
Settings → Security    — Gradio form that calls AppLock.configure()/disable()
mbPad (JS)             — one numbered-pad widget used by the lock page *and* the Settings form
mbLock (JS)            — header Lock button + idle timer (pauses while a job is running)
```
The gate is installed at start-up whether or not a lock exists and re-reads the state on every request, so enabling or disabling the
lock takes effect immediately without restarting the app.

## 4. Data model — `<data dir>/security.json`
```json
{"version": 1, "method": "pattern", "kdf": {"name": "scrypt", "n": 16384, "r": 8, "p": 1},
 "salt": "<b64>", "hash": "<b64>", "idle_minutes": 15, "created": "<iso>"}
```
Canonical secret forms: passcode `^[0-9]{4,16}$`; password 6–128 characters (Unicode NFC); pattern: 4–9 **distinct** digits 1–9 in order.
(Drag rule, as on phones: dragging across a dot that lies on the straight line between two dots includes it.)

## 5. User flows
1. **Enable** — Settings → Security → choose method → type secret twice (or draw the pattern) → *Save lock*. The page reloads to the lock
   screen; entering the secret proves it was remembered correctly.
2. **Unlock** — lock screen shows only the configured method. Wrong secret → message; repeated misses → countdown.
3. **Change / turn off** — enter the current secret first (passcode/password box or the pattern pad), then *Save lock* / *Turn off lock*.
4. **Lock now / auto-lock** — header Lock button, or after the chosen idle time (not while a job is running).
5. **Forgot it** — `--reset-lock`.

## 6. Failure modes and decisions
* Damaged `security.json` fails closed: the lock stays enabled, nothing verifies, and the lock page shows the `--reset-lock` instructions.
* Read-only data folder → saving fails with a clear message; lock stays as it was.
* Concurrent logins are fine (independent sessions, capped at 50).
* Restart → sessions are in memory, so everyone logs in again (intended); lock-out counters reset (an attacker cannot restart the app).
* Gradio `--auth` still works; it is an outer layer.

## 7. Test plan
Unit: validation of each secret type, hashing/verification, config round-trip and file mode, rate-limit escalation with a fake clock,
session expiry/revocation, corrupt file → fails closed, reset. ASGI integration (Starlette `TestClient`): locked page, 401 for API,
websocket refused, wrong/right secret, cookie flags, logout, CSRF header requirement, disabled lock = transparent. Real app in a
browser: enable each method, reload → lock screen, wrong secret, right secret (typed, keypad, pattern dragged and typed on numpad),
Lock button, change secret, turn off, `--reset-lock`.

## 8. Design changes found while implementing
* Saving moved out of a Gradio event into `POST /mb-lock/configure` on the gate. A Gradio handler cannot set cookies, and the first
  version reloaded the page after saving, which dropped the owner onto their own lock screen (or never reloaded at all). The endpoint
  sets a fresh session cookie, so the person who set the lock stays signed in; the header Lock button locks it on demand.
* The current secret is checked through the same brute-force limiter as the lock screen (`AppLock.apply`), so Settings is not a back door.
* The pad auto-mounted twice on the lock page (explicit mount plus the page scanner); `mount` is now idempotent.
* Gradio calls its own `/gradio_api/startup-events` on launch with no cookie; with the lock already enabled that returned 401 and the app refused to start. The gate now lets that one path through for direct loopback requests with no proxy headers only (tunnel/proxy traffic is never exempt). Regression test added; verified by starting the real app with a lock already set.
* A failed save keeps what was typed and does not snap the method radio back.

## 9. Critique (after implementation)
Verified: 43 unit/ASGI tests; full suite 342 OK; a real browser run of passcode, wrong secret, keypad and physical keys, pattern
(dragged and typed on the numpad), Lock button, change method, turn off (current secret required), no page errors.
Known limits, stated plainly:
* Short passcodes and patterns are low entropy (a 4-digit passcode is 10,000 options; a 4-node pattern far fewer). The lock-out slows
  guessing (5 misses, then 30 s doubling to 1 h per client address) but a long password is the strong choice.
* Lock-out is per IP. Behind a tunnel or proxy all visitors may share one address, so one attacker can lock others out for a while.
  The owner can always run `python app.py --reset-lock` on the host.
* Over plain `http://` on a LAN the secret travels unencrypted; Colab/Gradio share links are https. The cookie is `Secure` only when https is detected.
* Colab's embedded iframe may block the SameSite cookie; open the app in its own tab there. Not tested on Colab or Windows.
* The lock protects the web interface, not the files on disk or other processes on the machine. `security.json` holds only a salted hash.
* Idle auto-lock pauses while a job runs, so long merges are never interrupted.
