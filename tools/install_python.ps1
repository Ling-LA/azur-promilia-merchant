$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[Windows.Forms.Application]::EnableVisualStyles()
$form = New-Object Windows.Forms.Form
$form.Text = '家园行商 · 安装 Python'
$form.Width = 430
$form.Height = 110
$form.StartPosition = 'CenterScreen'
$form.ControlBox = $false
$status = New-Object Windows.Forms.Label
$status.AutoSize = $true
$status.Left = 16
$status.Top = 16
$status.Text = '正在从 python.org 下载 64 位 Python…'
$form.Controls.Add($status)
$form.Show()
$client = New-Object Net.WebClient
$installer = Join-Path ([IO.Path]::GetTempPath()) ("merchant-python-{0}.exe" -f [guid]::NewGuid())
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $url = 'https://www.python.org/ftp/python/3.14.5/python-3.14.5-amd64.exe'
    $job = $client.DownloadFileTaskAsync([uri]$url, $installer)
    while (!$job.IsCompleted) {
        [Windows.Forms.Application]::DoEvents()
        Start-Sleep -Milliseconds 120
    }
    $job.GetAwaiter().GetResult()
    $expected = 'F9C09F5ED6F796FD1A8BC5DDFA41715A494B453C4781F0E35D5077CF9FA58F6D'
    if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne $expected) {
        throw '下载内容与本版本 Python 安装包的 SHA-256 不一致。'
    }
    $signature = Get-AuthenticodeSignature -LiteralPath $installer
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.GetNameInfo('SimpleName',$false) -ne 'Python Software Foundation') {
        throw '安装程序未通过 Python Software Foundation 数字签名验证。'
    }
    $status.Text = '正在为当前用户安装 Python、Tk 和 pip…'
    $form.Refresh()
    $options = '/passive InstallAllUsers=0 Include_launcher=0 Include_test=0 Include_tcltk=1 Include_pip=1 PrependPath=0 AssociateFiles=0 Shortcuts=0'
    $child = Start-Process -FilePath $installer -ArgumentList $options -PassThru
    while (!$child.WaitForExit(150)) { [Windows.Forms.Application]::DoEvents() }
    if ($child.ExitCode -in @(1602,1223)) { exit 2 }
    if ($child.ExitCode -notin @(0,3010)) { throw "Python 安装未完成（$($child.ExitCode)）。" }
} catch {
    [void][Windows.Forms.MessageBox]::Show($_.Exception.Message, '家园行商 · 安装未完成')
    exit 1
} finally {
    $client.Dispose()
    $form.Dispose()
    if (Test-Path -LiteralPath $installer) { Remove-Item -LiteralPath $installer }
}
