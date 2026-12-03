package ua.jurimetrics.mobile;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.webkit.CookieManager;
import android.webkit.ValueCallback;
import android.webkit.SslErrorHandler;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.net.http.SslError;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.text.InputType;

import java.net.URI;
import java.net.URISyntaxException;

/** Thin authenticated Android client for a *deployed HTTPS* JuriMetrics Django server.
 * No JavaScript bridge, file access or local Python/JAR execution is enabled.
 */
public final class MainActivity extends Activity {
    private static final String PREFS = "jurimetrics_mobile";
    private static final String KEY_URL = "server_url";
    private WebView web;
    private ProgressBar progress;
    private TextView status;
    private Button retry;
    private String origin;
    private boolean lastLoadFailed;
    private static final int FILE_PICKER_REQUEST = 2716;
    private ValueCallback<Uri[]> pendingFileSelection;

    @Override @SuppressLint("SetJavaScriptEnabled")
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout column = new LinearLayout(this);
        column.setOrientation(LinearLayout.VERTICAL);
        column.setBackgroundColor(0xFFF7F9FC);
        LinearLayout toolbar = new LinearLayout(this);
        toolbar.setGravity(Gravity.CENTER_VERTICAL);
        toolbar.setPadding(18, 8, 12, 8);
        TextView title = new TextView(this);
        title.setText("JuriMetrics");
        title.setTextSize(20f);
        title.setTextColor(0xFF132238);
        toolbar.addView(title, new LinearLayout.LayoutParams(0, 56, 1f));
        Button settings = new Button(this);
        settings.setText("Сервер");
        settings.setOnClickListener(v -> promptServer());
        toolbar.addView(settings);
        retry = new Button(this);
        retry.setText("Повторити");
        retry.setOnClickListener(v -> {
            if (origin != null) { lastLoadFailed = false; web.reload(); }
            else promptServer();
        });
        toolbar.addView(retry);
        column.addView(toolbar);
        // Android 15 enforces edge-to-edge layouts. Keep controls out of system bars.
        column.setOnApplyWindowInsetsListener((view, insets) -> {
            view.setPadding(0, insets.getSystemWindowInsetTop(), 0,
                    insets.getSystemWindowInsetBottom());
            return insets;
        });
        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setMax(100);
        progress.setVisibility(View.GONE);
        column.addView(progress, new LinearLayout.LayoutParams(-1, 4));
        status = new TextView(this);
        status.setPadding(18, 10, 18, 10);
        status.setTextColor(0xFF8A2D33);
        status.setVisibility(View.GONE);
        column.addView(status);
        web = new WebView(this);
        column.addView(web, new LinearLayout.LayoutParams(-1, 0, 1f));
        setContentView(column);

        WebSettings ws = web.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setAllowFileAccess(false);
        ws.setAllowContentAccess(false);
        ws.setAllowFileAccessFromFileURLs(false);
        ws.setAllowUniversalAccessFromFileURLs(false);
        ws.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        ws.setJavaScriptCanOpenWindowsAutomatically(false);
        ws.setSupportMultipleWindows(false);
        ws.setSafeBrowsingEnabled(true);
        CookieManager.getInstance().setAcceptCookie(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web, false);
        web.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                    FileChooserParams params) {
                if (origin == null || !sameOrigin(Uri.parse(view.getUrl()))) return false;
                if (pendingFileSelection != null) {
                    pendingFileSelection.onReceiveValue(null);
                    pendingFileSelection = null;
                }
                pendingFileSelection = callback;
                Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                picker.addCategory(Intent.CATEGORY_OPENABLE);
                picker.setType("*/*");
                picker.putExtra(Intent.EXTRA_MIME_TYPES,
                        new String[] {"application/pdf", "text/plain", "text/csv", "application/json"});
                // Deliberately disallow selecting multiple files and file:// URIs.
                picker.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, false);
                try { startActivityForResult(picker, FILE_PICKER_REQUEST); }
                catch (ActivityNotFoundException ex) {
                    pendingFileSelection.onReceiveValue(null);
                    pendingFileSelection = null;
                    message("Немає засобу вибору документа.");
                }
                return true;
            }
            @Override public void onProgressChanged(WebView view, int value) {
                progress.setProgress(value);
                progress.setVisibility(value < 100 ? View.VISIBLE : View.GONE);
            }
        });
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri target = request.getUrl();
                if (sameOrigin(target)) return false;
                if (request.isForMainFrame() && "https".equalsIgnoreCase(target.getScheme())) {
                    try { startActivity(new Intent(Intent.ACTION_VIEW, target)); }
                    catch (ActivityNotFoundException e) { message("Немає програми для відкриття посилання."); }
                }
                return true;
            }
            @Override public void onReceivedSslError(WebView view, SslErrorHandler handler, SslError error) {
                lastLoadFailed = true;
                handler.cancel();
                message("Помилка TLS-сертифіката. З'єднання заблоковано.");
            }
            @Override public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) { lastLoadFailed = true; message("Сервер недоступний. Перевірте інтернет і адресу сервера."); }
            }
            @Override public void onReceivedHttpError(WebView view, WebResourceRequest request,
                    android.webkit.WebResourceResponse response) {
                if (request.isForMainFrame() && response.getStatusCode() >= 400) {
                    lastLoadFailed = true;
                    message("Помилка сервера: HTTP " + response.getStatusCode() + ". Натисніть «Повторити».");
                }
            }
            @Override public void onPageStarted(WebView view, String url, android.graphics.Bitmap favicon) {
                lastLoadFailed = false;
            }
            @Override public void onPageFinished(WebView view, String url) {
                if (!lastLoadFailed && url != null && sameOrigin(Uri.parse(url))) status.setVisibility(View.GONE);
            }
        });
        String saved = getPreferences(MODE_PRIVATE).getString(KEY_URL, "");
        if (validServer(saved)) {
            origin = saved.replaceAll("/+$", "");
            // Preserve the user's form and page during rotation/configuration changes.
            if (state == null || web.restoreState(state) == null) openServer(saved);
        } else promptServer();
    }

    private static boolean validServer(String input) {
        try {
            URI uri = new URI(input);
            return "https".equalsIgnoreCase(uri.getScheme()) && uri.getHost() != null
                    && uri.getUserInfo() == null && uri.getRawQuery() == null
                    && uri.getRawFragment() == null && uri.getPort() == -1
                    && (uri.getRawPath() == null || uri.getRawPath().isEmpty() || "/".equals(uri.getRawPath()));
        } catch (URISyntaxException e) { return false; }
    }

    private boolean sameOrigin(Uri target) {
        if (origin == null || target == null) return false;
        Uri base = Uri.parse(origin);
        return "https".equalsIgnoreCase(target.getScheme())
                && base.getHost() != null && base.getHost().equalsIgnoreCase(target.getHost())
                && target.getPort() == -1;
    }

    private void promptServer() {
        EditText input = new EditText(this);
        input.setSingleLine(true);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        input.setHint("https://your-domain.example");
        input.setText(getPreferences(MODE_PRIVATE).getString(KEY_URL, ""));
        LinearLayout box = new LinearLayout(this);
        box.setPadding(28, 12, 28, 8);
        box.addView(input, new LinearLayout.LayoutParams(-1, -2));
        AlertDialog dialog = new AlertDialog.Builder(this)
                .setTitle("Адреса сервера JuriMetrics")
                .setMessage("Вкажіть HTTPS-адресу вашого розгорнутого Django-сервера. Локальний сервер Windows тут не працюватиме.")
                .setView(box)
                .setPositiveButton("Підключитися", null)
                .setNegativeButton("Скасувати", (d, which) -> { if (origin == null) message("Вкажіть адресу HTTPS-сервера."); })
                .create();
        dialog.setOnShowListener(d -> dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
            String url = input.getText().toString().trim();
            if (!validServer(url)) {
                input.setError("Потрібна HTTPS-адреса домену без шляху та параметрів");
                return;
            }
            getPreferences(MODE_PRIVATE).edit().putString(KEY_URL, url).apply();
            openServer(url);
            dialog.dismiss();
        }));
        dialog.show();
    }

    private void openServer(String url) {
        origin = url.replaceAll("/+$", "");
        status.setVisibility(View.GONE);
        web.loadUrl(origin + "/");
    }

    private void message(String text) {
        status.setText(text);
        status.setVisibility(View.VISIBLE);
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != FILE_PICKER_REQUEST || pendingFileSelection == null) return;
        ValueCallback<Uri[]> callback = pendingFileSelection;
        pendingFileSelection = null;
        Uri selected = resultCode == RESULT_OK && data != null ? data.getData() : null;
        if (selected == null || !"content".equalsIgnoreCase(selected.getScheme())) {
            callback.onReceiveValue(null);
            return;
        }
        String mime = getContentResolver().getType(selected);
        if (mime == null || !(mime.equals("application/pdf") || mime.equals("text/plain")
                || mime.equals("text/csv") || mime.equals("application/json"))) {
            message("Оберіть PDF, TXT, CSV або JSON.");
            callback.onReceiveValue(null);
            return;
        }
        callback.onReceiveValue(new Uri[] { selected });
    }

    @Override protected void onSaveInstanceState(Bundle outState) {
        web.saveState(outState);
        super.onSaveInstanceState(outState);
    }

    @Override public void onBackPressed() {
        if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    @Override protected void onDestroy() {
        if (pendingFileSelection != null) {
            pendingFileSelection.onReceiveValue(null);
            pendingFileSelection = null;
        }
        CookieManager.getInstance().flush();
        web.destroy();
        super.onDestroy();
    }
}
