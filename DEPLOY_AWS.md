# Deploying Lumina (API + n8n) to AWS EC2

This runbook stands up the Lumina FastAPI backend and n8n on a **single EC2
instance** with Docker Compose. n8n calls the API over the internal Docker
network. You reach the n8n UI over an SSH tunnel, so Google OAuth works without a
domain or HTTPS certificate.

```
┌──────────── EC2 t3.small (Ubuntu 24.04, 2 GB RAM + 2 GB swap) ───────┐
│  docker compose:                                                     │
│    lumina-api  (FastAPI :8000, internal only)                        │
│    n8n 3.5.4   (:5678, reached via SSH tunnel)                       │
│  n8n → http://lumina-api:8000/...  (internal Docker DNS)             │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 0. Before you start: the account

**The AWS free tier changed for accounts created on or after 15 July 2025.** There
is no longer a 12-month free `t2.micro`/`t3.micro`. New accounts get a **Free plan**:

- **Credits:** $100 at sign-up, plus up to $100 more for trying certain services.
  EC2, disk and public-IP usage are paid from these credits.
- **Duration:** the plan ends **6 months after sign-up or when the credits run out,
  whichever comes first**. After that you upgrade to a paid plan or the account
  closes, so set a reminder for the 6-month date.
- **Instance types:** **`t3.small` (2 GB RAM) is eligible** for these accounts. Use it:
  `torch`, the embedding model, the reranker and n8n together are tight on 1 GB.
- **Eligibility:** AWS's FAQ says people who have had an AWS account before are not
  eligible for Free plan credits. Check **Billing → Credits** after signing up to
  see what was actually applied.

Confirm which types are eligible in your region:

```bash
aws ec2 describe-instance-types --filters Name=free-tier-eligible,Values=true \
  --query "InstanceTypes[].InstanceType" --output text
```

**Do these first, in the console:**

1. **Billing → Budgets → Create budget → "Zero spend budget"** (or a $5 monthly
   budget). You get an email as soon as anything is charged.
2. **Close out the old account** if it still exists. Terminate its EC2 instance,
   **release its Elastic IP** (an unattached Elastic IP is billed hourly), and delete
   leftover EBS volumes and snapshots. An expired free tier keeps billing whatever
   is still running.
3. **Use an IAM user, not the root account.** Turn on MFA for root, then create an
   IAM user for daily use and for the CLI (`aws configure`).
4. **Pick a region** and stay in it. `ap-south-1` (Mumbai) has the widest instance
   availability; `ap-south-2` (Hyderabad) also works.

---

## 1. Launch the EC2 instance

AWS Console → EC2 → **Launch instance**:

- **Name:** `lumina`
- **AMI:** Ubuntu Server 24.04 LTS
- **Instance type:** `t3.small` (shows a "Free tier eligible" label)
- **Key pair:** create one and download it (e.g. `lumina.pem`). This is how you SSH in.
- **Storage:** **20 GB gp3**. The default 8 GB fills up once Docker images and the
  torch layers land.
- **Security group, inbound rules:**
  | Type | Port | Source | Why |
  |------|------|--------|-----|
  | SSH  | 22   | **My IP** | admin access and the tunnel |
  | *(nothing else)* | | | the API and n8n stay private; you tunnel in |
- **Advanced details:**
  - **Credit specification: Standard.** T3 instances default to *Unlimited*, which
    bills extra when the CPU bursts for long periods (e.g. while loading models).
    *Standard* throttles instead of charging.
  - **Metadata version: V2 only (token required).** This blocks the classic
    server-side request forgery path to instance credentials. Lumina's URL fetcher
    already refuses `169.254.169.254`; this is a second layer.

**Elastic IP (optional, recommended):** EC2 → Elastic IPs → Allocate → Associate
with the instance. The IP then stays the same across stop/start. Every public IPv4
address costs about $0.005/hour (~$3.60/month) from your credits, Elastic or not.
**Release it** if you ever terminate the instance.

---

## 2. First-boot setup (SSH in)

On Windows, restrict the key file once so SSH accepts it:

```powershell
icacls lumina.pem /inheritance:r /grant:r "$($env:USERNAME):(R)"
ssh -i lumina.pem ubuntu@<PUBLIC_IP>
```

On the server:

```bash
# 2 GB swap: headroom for model loading even on 2 GB RAM
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Docker + compose plugin
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git
sudo usermod -aG docker ubuntu
newgrp docker   # apply the group without logging out
```

---

## 3. Get the code and secrets onto the server

```bash
git clone https://github.com/vinaymoger1836/Lumina.git
cd Lumina
```

`.env` is not in git. The quickest route is to copy your local one from **your
laptop**, then edit it on the server:

```powershell
scp -i lumina.pem .env ubuntu@<PUBLIC_IP>:~/Lumina/.env
```

```bash
nano ~/Lumina/.env
```

Check these values in particular:

| Variable | Value on the server |
|----------|---------------------|
| `GROQ_API_KEY` | your **current** key (the old one expired) |
| `QDRANT_URL`, `QDRANT_API_KEY` | same as local |
| `QDRANT_COLLECTION` | `lumina_docs_hybrid` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` |
| `TAVILY_API_KEY` | same as local |
| `N8N_WEBHOOK_TOKEN` | any long random string (the API and n8n both read it from this file) |
| `ADMIN_PASSWORD` | set it to allow `DELETE /documents`; leave empty to disable deletion |
| `DIGEST_RECIPIENT` | the email address for the daily digest |
| `N8N_HOST` / `WEBHOOK_URL` | keep `localhost` / `http://localhost:5678/` so OAuth works through the tunnel |
| `HUGGINGFACE_TOKEN` | **delete this line**; the server doesn't need it |

> Values must not contain `#` or backticks. n8n 2.0+ reads `#` as the start of a
> comment and silently cuts the value short. `secrets.token_urlsafe()` output is safe.

---

## 4. Build and start

```bash
docker compose up -d --build      # the first build is slow (torch layer)
docker compose logs -f lumina-api # wait for "Application startup complete", then Ctrl-C
```

Check the API from the server. Its port isn't published and the slim image has no
`curl`, so use Python inside the container:

```bash
docker compose exec lumina-api python -c \
  "import urllib.request; print(urllib.request.urlopen('http://localhost:8000/health').read().decode())"
# -> {"status":"ok"}

docker compose exec lumina-api python -c \
  "import urllib.request; print(urllib.request.urlopen('http://localhost:8000/documents').read().decode()[:300])"
# -> lists the documents in lumina_docs_hybrid
```

Check memory with `free -h`. If the API keeps restarting (`docker compose ps`
shows it restarting, or the logs show `Killed`), it ran out of memory. Confirm the
swap is active (`swapon --show`).

---

## 5. Reach the n8n UI (SSH tunnel)

From **your laptop**:

```bash
ssh -i lumina.pem -L 5678:localhost:5678 ubuntu@<PUBLIC_IP>
```

Keep it open and browse to **http://localhost:5678**. On the first visit, create
the n8n owner account.

---

## 6. Google OAuth (Drive + Gmail)

**Reuse your existing Google Cloud project**; it isn't tied to AWS. Its OAuth
client already lists `http://localhost:5678/rest/oauth2-credential/callback` as a
redirect URI, and the tunnel makes the new server answer on that exact address.

1. In Google Cloud Console → **APIs & Services → Credentials**, open the OAuth client
   and copy the **Client ID**. If you don't have the **client secret** saved, use
   **Add secret** and copy the new one.
2. In n8n → **Credentials → New**:
   - **Google Drive OAuth2 API**: paste the Client ID and secret → **Sign in with Google**.
   - **Gmail OAuth2 API**: same again.
3. If the sign-in fails with `403: access_denied`, add your Gmail address as a
   **Test user** on the OAuth consent screen.

> **Weekly expiry:** while the consent screen's publishing status is **Testing**,
> Google refresh tokens expire after **7 days**, so the Drive and Gmail credentials
> stop working weekly. To avoid that, set the app to **In production**. For personal
> use you click through an "unverified app" warning once and the tokens then last.

---

## 7. Import and wire the workflows

In n8n → **Workflows → Import from File**, import:

- `n8n/workflows/drive_auto_ingest.json`
- `n8n/workflows/daily_digest_email.json`

(Upload them from your laptop through the browser. The files are also in
`~/Lumina/n8n/workflows/` on the server.)

In each workflow:

- **Drive trigger + Download** → select the **Google Drive OAuth2** credential and
  set **folderToWatch** to the Drive folder you'll drop PDFs into. Use the folder
  itself, not a file inside it.
- **Gmail node** → select the **Gmail OAuth2** credential.
- The HTTP nodes read `LUMINA_API_BASE`, `N8N_WEBHOOK_TOKEN` and `DIGEST_RECIPIENT`
  from the container environment, so there's nothing to edit there.

**Test:** in each workflow click **Execute Workflow** once.
- Drive: drop a PDF in the folder → it should POST to `/ingest/pdf` and return 200.
- Digest: it should call `/webhooks/digest` and send the email.

When both pass, click **Publish** on each workflow. n8n 2.0+ replaced the old
"Active" toggle, and an unpublished workflow's trigger never fires.

---

## 8. Verify end-to-end

- Drop a new PDF in the watched Drive folder. Within about a minute it's ingested
  (`docker compose logs -f lumina-api` shows the `/ingest/pdf` call), and it
  appears in the Knowledge base list on the HF Space, which uses the same Qdrant
  collection.
- The digest runs daily at **15:00 IST** (`GENERIC_TIMEZONE=Asia/Kolkata`). Run
  the digest workflow manually to test it sooner.

---

## Operations

| Task | Command (on the server) |
|------|-------------------------|
| Update after pushing new code | `cd ~/Lumina && git pull && docker compose up -d --build` |
| Restart everything | `docker compose restart` |
| Tail API logs | `docker compose logs -f lumina-api` |
| Check memory/swap | `free -h` |
| Stop the containers (keeps data) | `docker compose down` |
| Upgrade n8n | change the pinned tag in `docker-compose.yml` after reading n8n's release notes, then `docker compose up -d` |

**Watching cost:** check **Billing → Credits** after the first day to see how fast
credits are being used, and again weekly. To pause spending, **stop** the instance
(compute charges stop; the disk and any Elastic IP are still billed). **Terminating**
deletes the `n8n-data` volume, which holds the workflows and Google credentials;
you'd re-import the JSON files and reconnect Google next time.
