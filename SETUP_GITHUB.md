# Put the AI stock report on a family website (free)

**What you get:** a web address like `https://yourname.github.io/ai-stock-bot/` that you can send to your family. GitHub runs the bot on its own computers every weekday at about 6:15 pm (Atlantic time) and updates the page. Your laptop doesn't need to be on.

**Cost:** free. **Time:** about 15 minutes, all in the web browser. Nothing to install.

**Who can see it:** anyone who has the link. Search engines are told not to list it. The page shows only the stock signals, with no holdings, no amounts and no stars marking your own stocks.

---

## Step 1 - Make a GitHub account (3 min)

1. Go to **github.com** and click **Sign up**. Use a personal email, not your work one.
2. Pick a **username**. It becomes part of your link, e.g. `gdhir` gives `https://gdhir.github.io/ai-stock-bot/`.
3. Confirm your email.

## Step 2 - Create the project (2 min)

1. Click the **+** at the top right, then **New repository**.
2. **Repository name:** `ai-stock-bot`
3. Choose **Public**. The free website only works with public projects.
4. Leave everything else as it is and click **Create repository**.

## Step 3 - Upload the files (3 min)

1. Unzip **ai-stock-bot-web.zip** on your laptop.
2. On the new project page, click the link **uploading an existing file**.
3. Open the unzipped **ai-stock-bot-web** folder. Select **everything inside it**, including the **.github** folder, and drag it all onto the GitHub page.
4. Wait for the files to finish uploading, then click **Commit changes** at the bottom.

**Check:** the project page should now list a **.github** folder. If it doesn't, the browser skipped it. Fix it like this:
- Click **Add file** -> **Create new file**.
- In the name box, type exactly: `.github/workflows/daily-signals.yml`
- Open **workflow-copy.txt** from the unzipped folder in Notepad, copy everything, and paste it into the big box.
- Click **Commit changes**.

## Step 4 - Switch on the website (1 min)

1. In your project, click **Settings** (top menu), then **Pages** (left menu).
2. Under **Build and deployment** -> **Source**, choose **GitHub Actions**.

## Step 5 - First run (click, then wait about 15-20 minutes)

1. Click **Actions** in the top menu. If GitHub asks, click the green button to enable workflows.
2. On the left, click **Daily AI stock signals**.
3. On the right, click **Run workflow**, then the green **Run workflow** button.
4. A run appears with a yellow dot. When it turns into a **green check**, the site is live.

## Step 6 - Get the link and share it

1. Go to **Settings** -> **Pages**. At the top it says **"Your site is live at ..."**. That's your link.
2. Send it to your family. On a phone, they can add it to the home screen:
   - **iPhone:** Share -> *Add to Home Screen*
   - **Android:** menu -> *Add to Home screen*

From now on it updates itself every weekday. You don't need to do anything.

---

## If something goes wrong

| What you see | What to do |
|---|---|
| A **red X** on a run | Click the run, then click **Run the bot** to see the messages. Send a screenshot. |
| Lots of "n/a" or missing stocks | Yahoo sometimes slows down requests from cloud computers. It usually clears by the next run. To try now, use **Run workflow** again. |
| The page shows "404" | Check Step 4 (Source = GitHub Actions) and wait a few minutes after the first green check. |
| No run happened today | Weekends and market holidays are normal. GitHub can also start runs a few minutes late. |

## Changing things later

- **Which stocks, or how many:** open **config.json** in your project, click the pencil icon, edit `universe` (for example `"auto_top": 50`), then **Commit changes**.
- **Pause it:** **Actions** -> **Daily AI stock signals** -> the **...** button -> **Disable workflow**.
- **Remove everything:** **Settings** -> scroll to the bottom -> **Delete this repository**.

Signals come from simple rules on price, headlines, analyst and market data. They are not financial advice and can be wrong.
