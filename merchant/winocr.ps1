param([switch]$CheckLanguage)
$ErrorActionPreference = "Stop"
$utf8 = New-Object System.Text.UTF8Encoding($false)
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$op = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and
    $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Wait-Operation($operation, [Type]$resultType) {
    $task = $op.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $task.GetAwaiter().GetResult()
}
$languages = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
$engine = $null
foreach ($language in $languages) {
    if ($language.LanguageTag -match '^zh(-|$)' -and $language.Script -eq 'Hans') {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
        if ($engine) { break }
    }
}
if ($CheckLanguage) {
    if ($engine) {
        [Console]::WriteLine("Windows OCR: " + $engine.RecognizerLanguage.LanguageTag)
        exit 0
    }
    $tags = @($languages | ForEach-Object { $_.LanguageTag })
    [Console]::Error.WriteLine("No Simplified Chinese OCR engine. Installed OCR languages: [" + ($tags -join ', ') + "]")
    exit 2
}
while ($null -ne ($path = [Console]::ReadLine())) {
    if (!$engine) {
        [Console]::WriteLine((ConvertTo-Json -Compress -InputObject @{code='language_unavailable'; error='Windows Simplified Chinese OCR is unavailable.'}))
        continue
    }
    $stream = $null
    $bitmap = $null
    try {
        $file = Wait-Operation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
        $stream = Wait-Operation ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Wait-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Wait-Operation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $result = Wait-Operation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $words = @(foreach ($line in $result.Lines) {
            foreach ($word in $line.Words) {
                $r = $word.BoundingRect
                ,@($word.Text, $r.X, $r.Y, $r.Width, $r.Height)
            }
        })
        $reply = @{words=$words; angle=$result.TextAngle; width=$bitmap.PixelWidth; height=$bitmap.PixelHeight}
        [Console]::WriteLine((ConvertTo-Json -Compress -Depth 4 -InputObject $reply))
    } catch {
        [Console]::WriteLine((ConvertTo-Json -Compress -InputObject @{error=$_.Exception.Message}))
    } finally {
        if ($bitmap) { $bitmap.Dispose() }
        if ($stream) { $stream.Dispose() }
    }
}
