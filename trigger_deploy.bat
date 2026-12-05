@echo off
echo Triggering Render deployment...
if "%RENDER_DEPLOY_KEY%"=="" (
    echo ❌ RENDER_DEPLOY_KEY environment variable not set.
    echo    Set it with: setx RENDER_DEPLOY_KEY "your-key-here"
    exit /b 1
)
curl -s -X POST "https://api.render.com/deploy/srv-d1g2q7vfte5s7385vmag?key=%RENDER_DEPLOY_KEY%" >nul
if %errorlevel%==0 (
    echo ✅ Deploy triggered successfully.
) else (
    echo ❌ Failed to trigger deploy.
)
