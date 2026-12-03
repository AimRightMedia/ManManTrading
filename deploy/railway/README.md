# Hosting adesk on Railway

Railway keeps the robot running all day in the cloud and gives you a private web address for the dashboard,
so you can check it from your phone or any computer.

One Railway service runs three things together (`deploy/railway/start.sh`):

| Part | What it does |
|---|---|
| `main.py loop` | The robot. It checks the market at 08:30, every 30 minutes, and after close (New York time) |
| `main.py monitor-tick` every 5 minutes | The watchdog. It raises an alarm if the robot goes silent |
| The dashboard | The web page you open. It asks for a password first |

Everything the robot remembers (`state/`, `logs/`, `cache/`, `reports/`) is kept on a Railway **volume**, a saved
disk that survives restarts and redeploys. The project stays **read-only**: it never places trades.

## Before you start (on your own computer, once)

TradeStation's login opens a web browser, so it can't happen on Railway. Do it once at home:

1. Clone the project and install it (README "Quick start", steps 1 and 4).
2. Run `python main.py login`, then approve in the browser.
3. Open `.env` and copy the long value after `TS_REFRESH_TOKEN=`. You'll paste it into Railway below.

If TradeStation gives you a choice for your API key, pick refresh tokens that **don't rotate or expire**. If yours
do rotate, the robot saves each new token on the volume, so restarts keep working.

## Set up Railway

Railway's screens change from time to time, so the button names may differ a little.

1. **Make an account** at railway.com and sign in with GitHub. Hosting needs a paid plan; the small one is enough.
2. **New Project → Deploy from GitHub repo →** pick **ManManTrading**. If it asks, allow Railway to see that repo.
3. **Choose the branch.** Open the service, then **Settings → Source**, and set the branch to the one with these
   files (`claude/peaceful-goldberg-626c3g`, or `main` once it's merged).
4. **Add the volume.** Right-click the service (or use the command palette), choose **Attach volume**, and set the
   mount path to **`/data`**.
5. **Add the variables.** Open the service's **Variables** tab and add each one:

   | Name | Value |
   |---|---|
   | `ADESK_DASHBOARD_PASSWORD` | A long password you make up (12+ characters). You type this to open the dashboard |
   | `TS_CLIENT_ID` | From your TradeStation API key |
   | `TS_CLIENT_SECRET` | From your TradeStation API key |
   | `TS_ACCOUNT_ID` | Your TradeStation account number |
   | `TS_REFRESH_TOKEN` | The value you copied from `.env` |
   | `TS_ENVIRONMENT` | `sim` (practice money) |
   | `POLYGON_API_KEY` | From polygon.io |
   | `ANTHROPIC_API_KEY` | From console.anthropic.com. Skip it if you set `analyst.enabled: false` in `settings.yaml` |

6. **Get your web address.** Go to **Settings → Networking → Generate Domain**. Railway gives you a link like
   `something.up.railway.app`.
7. **Deploy.** Railway builds the app; the first build takes a few minutes. Open your link and type your password.

## Everyday use

- **See what it's doing:** the service's **Deployments → View logs**.
- **Change a setting:** edit `settings.yaml` on GitHub (same branch). Railway redeploys by itself.
- **Logged in to TradeStation again?** Paste the new token into the `TS_REFRESH_TOKEN` variable. The next start
  uses it.
- **Keep it to one copy.** Never raise the replica count above 1, or the robot would run twice.

## If it won't start

The logs show a line starting with `STARTUP ERROR:` that says exactly what's missing:

| Message mentions | Fix |
|---|---|
| no volume attached | Step 4: attach a volume at `/data` |
| `ADESK_DASHBOARD_PASSWORD` | Step 5: add the password (12+ characters) |
| `TS_REFRESH_TOKEN` | Step 5: add the token from your computer's `.env` |
| configuration is incomplete | The lines above it name each missing variable |

## Safety notes

- Railway variables are secret. They are never put in the code or on GitHub, and `.env` is never copied into the
  app image (`.dockerignore`).
- Anyone with your link sees only the password box. Use a password you don't use anywhere else.
- Leave `TS_ENVIRONMENT=sim` and `account.equity_source: manual` until you've watched it for a few weeks.
