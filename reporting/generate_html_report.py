import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional

# Import BacktestHarness and Config from the engine. This assumes master_backtest.py
# is in the repo root and defines these names. Importing may run side effects
# (data fetching) when module import executes; if that is a concern, refactor
# BacktestHarness.metrics into a lightweight utility module.
try:
    from master_backtest import BacktestHarness, Config
except Exception:
    # Fallback: declare minimal stand-ins so the module can be imported for linting
    BacktestHarness = None
    Config = None


def generate_html_report(
    bot_name: str,
    results_df: pd.DataFrame,
    config: Config,
    output_path: str = "backtest_report.html"
):
    """Produce a self-contained HTML page with the animated bot and interactive charts.

    Parameters
    - bot_name: display name for the bot
    - results_df: DataFrame containing at least ['Benchmark_Equity','Strategy_Equity',
      'Strategy_Net_Simple_Ret','Bench_Simple_Ret','Trade_Indicator'] indexed by datetime
    - config: Config object (used only to construct a BacktestHarness for metrics)
    - output_path: path to write the self-contained HTML report
    """
    # --- Compute metrics for the bot's eye glow ---
    if BacktestHarness is None:
        raise RuntimeError("BacktestHarness import failed; ensure master_backtest.py is importable.")

    harness = BacktestHarness(config)
    metrics = harness.metrics(results_df, use_strategy=True)
    sharpe = metrics.get('Sharpe', 0.0)

    # Eye colour logic: green > 1, yellow 0‑1, red < 0
    if sharpe > 1.0:
        eye_color = "#00ffcc"   # strong green
        glow = "20px"
    elif sharpe > 0:
        eye_color = "#ffcc00"   # yellow
        glow = "10px"
    else:
        eye_color = "#ff3333"   # red
        glow = "5px"

    # Pulse speed: faster with higher abs(Sharpe)
    pulse_duration = max(0.6, 2.5 - abs(sharpe) * 0.5)

    # A tiny helper for Sharpe class
    def sharpe_class(val: float) -> str:
        if val > 1:
            return "sharpe-positive"
        if val > 0:
            return "sharpe-neutral"
        return "sharpe-negative"

    # --- Build equity + drawdown subplots with Plotly ---
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=("Equity Curve", "Drawdown")
    )

    # Equity curves
    fig.add_trace(go.Scatter(
        x=results_df.index, y=results_df['Benchmark_Equity'],
        name='Benchmark', line=dict(color='gray', dash='dash')
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=results_df.index, y=results_df['Strategy_Equity'],
        name='Strategy', line=dict(color='blue', width=2)
    ), row=1, col=1)

    # Drawdown
    bench_dd = (results_df['Benchmark_Equity'] / results_df['Benchmark_Equity'].cummax() - 1) * 100
    strat_dd = (results_df['Strategy_Equity'] / results_df['Strategy_Equity'].cummax() - 1) * 100
    fig.add_trace(go.Scatter(
        x=results_df.index, y=bench_dd,
        fill='tozeroy', name='Benchmark DD', line=dict(color='gray')
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=results_df.index, y=strat_dd,
        fill='tozeroy', name='Strategy DD', line=dict(color='red')
    ), row=2, col=1)

    fig.update_layout(height=700, hovermode='x unified', showlegend=True)
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)

    # Convert Plotly figure to HTML div
    plot_div = fig.to_html(full_html=False, include_plotlyjs='cdn')

    # --- Assemble the final HTML ---
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Backtest Report 	6 {bot_name}</title>
        <style>
            /* ===== YOUR BOT CSS (exact) ===== */
            .trading-bot {{
                position: relative;
                width: 60px;
                margin: 20px auto 10px;
                animation: hover-smooth 3s ease-in-out infinite alternate;
            }}
            @keyframes hover-smooth {{
                0% {{ transform: translateY(0px); }}
                100% {{ transform: translateY(-15px); }}
            }}
            .bot-arm {{
                position: absolute;
                top: 40px;
                width: 10px;
                height: 30px;
                background: #555;
                border-radius: 5px;
                transform-origin: top center;
            }}
            .left-arm {{
                left: -15px;
                animation: arm-swing-left 3s ease-in-out infinite alternate;
            }}
            .right-arm {{
                right: -15px;
                animation: arm-swing-right 3.2s ease-in-out infinite alternate;
            }}
            @keyframes arm-swing-left {{
                0% {{ transform: rotate(10deg); }}
                100% {{ transform: rotate(-5deg); }}
            }}
            @keyframes arm-swing-right {{
                0% {{ transform: rotate(-10deg); }}
                100% {{ transform: rotate(5deg); }}
            }}
            .bot-eye {{
                width: 20px;
                height: 5px;
                background: {eye_color};
                border-radius: 2px;
                box-shadow: 0 0 {glow} {eye_color};
                margin: 10px auto;
                animation: pulse-eye {pulse_duration:.1f}s ease-in-out infinite alternate;
            }}
            @keyframes pulse-eye {{
                0% {{ opacity: 0.4; box-shadow: 0 0 5px {eye_color}; }}
                100% {{ opacity: 1; box-shadow: 0 0 {glow} {eye_color}; }}
            }}
            .bot-head {{
                width: 40px;
                height: 30px;
                background: #333;
                border-radius: 8px;
                margin: 0 auto;
            }}
            .bot-body {{
                width: 50px;
                height: 50px;
                background: #444;
                border-radius: 10px;
                margin: 5px auto;
            }}
            /* Additional page styling */
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: #1e1e2f;
                color: #ccc;
                margin: 0;
                padding: 20px;
                display: flex;
                flex-direction: column;
                align-items: center;
            }}
            .container {{
                width: 100%;
                max-width: 1000px;
            }}
            h1 {{
                text-align: center;
                color: #00ffcc;
                margin-bottom: 0;
            }}
            .metrics {{
                display: flex;
                justify-content: space-around;
                margin: 20px 0;
                background: #2a2a3a;
                border-radius: 8px;
                padding: 15px;
            }}
            .metric-box {{
                text-align: center;
                color: #fff;
            }}
            .metric-box .value {{
                font-size: 1.8em;
                font-weight: bold;
            }}
            .metric-box .label {{
                font-size: 0.8em;
                color: #aaa;
            }}
            .sharpe-positive {{ color: #00ffcc; }}
            .sharpe-neutral  {{ color: #ffcc00; }}
            .sharpe-negative {{ color: #ff3333; }}
        </style>
    </head>
    <body>
        <div class="container">
            <!-- Animated Bot -->
            <div class="trading-bot">
                <div class="bot-head">
                    <div class="bot-eye"></div>
                </div>
                <div class="bot-body"></div>
                <div class="bot-arm left-arm"></div>
                <div class="bot-arm right-arm"></div>
            </div>
            <h1>{bot_name} 	6 Backtest Report</h1>
            
            <!-- Metrics summary -->
            <div class="metrics">
                <div class="metric-box">
                    <div class="value">{metrics['Total Return %']:.2f}%</div>
                    <div class="label">Total Return</div>
                </div>
                <div class="metric-box">
                    <div class="value">{metrics['CAGR %']:.2f}%</div>
                    <div class="label">CAGR</div>
                </div>
                <div class="metric-box">
                    <div class="value {sharpe_class(sharpe)}">{sharpe:.2f}</div>
                    <div class="label">Sharpe</div>
                </div>
                <div class="metric-box">
                    <div class="value">{metrics['Max Drawdown %']:.2f}%</div>
                    <div class="label">Max Drawdown</div>
                </div>
                <div class="metric-box">
                    <div class="value">{metrics['Trades']}</div>
                    <div class="label">Trades</div>
                </div>
            </div>
            
            <!-- Plotly chart -->
            {plot_div}
        </div>
    </body>
    </html>
    """

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"📄 Report saved to {output_path}")
