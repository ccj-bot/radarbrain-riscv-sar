#requires -Version 5.1
<#
Create editable shapes with desktop Microsoft Visio in the signed-in user's session.
  .\Draw-RadarVisio.ps1 -Scene .\scene.json -OutDir .\Visio-output
The scene contains the lesson text and geometry only; no radar file is needed.
#>
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Scene,[Parameter(Mandatory)][string]$OutDir)
$ErrorActionPreference='Stop'
$sc=Get-Content -LiteralPath $Scene -Encoding UTF8 -Raw | ConvertFrom-Json
$fullOut=[IO.Path]::GetFullPath($OutDir)
if(Test-Path -LiteralPath $fullOut){throw "Use a new output directory: $fullOut"}
$docPath=[IO.Path]::Combine($fullOut,'Radar-FFT.vsdx')
if($sc.documentName){
    $leaf=[string]$sc.documentName
    if([IO.Path]::GetFileName($leaf) -cne $leaf -or [IO.Path]::GetExtension($leaf) -ine '.vsdx'){throw 'Expected a VSDX filename'}
    $docPath=[IO.Path]::Combine($fullOut,$leaf)
}
$app=$null; $doc=$null; $page=$null; $fontId=$null; $fontIds=@{}
function Put-Cell($s,[string]$key,[string]$value){$s.CellsU($key).FormulaU=$value}
function In-Text([double]$v){return ($v.ToString('R',[Globalization.CultureInfo]::InvariantCulture)+' in')}
function RGB-Text([string]$c){
    $v=[Convert]::ToInt32($c.Substring(1),16)
    return ('RGB({0},{1},{2})' -f (($v -shr 16) -band 255),(($v -shr 8) -band 255),($v -band 255))
}
try {
    $app=New-Object -ComObject Visio.InvisibleApp
    $app.AlertResponse=7
    [void][IO.Directory]::CreateDirectory($fullOut)
    $doc=$app.Documents.Add('')
    foreach($font in $doc.Fonts){
        $fontIds[[string]$font.Name]=$font.ID
        if($null -eq $fontId -and $font.Name -in @('Microsoft YaHei','Microsoft YaHei UI','DengXian','SimHei')){$fontId=$font.ID}
    }
    $unit=[double]$sc.pxPerIn; $pageHeight=[double]$sc.height
    $count=0
    foreach($drawing in $sc.pages){
        $count++
        if($count -eq 1){$page=$doc.Pages.Item(1)}else{$page=$doc.Pages.Add()}
        $page.Name=[string]$drawing.name
        Put-Cell $page.PageSheet 'PageWidth' (In-Text ($sc.width/$unit))
        Put-Cell $page.PageSheet 'PageHeight' (In-Text ($sc.height/$unit))
        if($page.PageSheet.CellExistsU('DrawingResizeType',0)){Put-Cell $page.PageSheet 'DrawingResizeType' '0'}
        $byName=@{}
        foreach($a in $drawing.shapes){
            if($a.kind -in 'rect','ellipse'){
                if($a.kind -eq 'ellipse'){$shape=$page.DrawOval($a.x/$unit,($pageHeight-$a.y-$a.h)/$unit,($a.x+$a.w)/$unit,($pageHeight-$a.y)/$unit)}
                else{$shape=$page.DrawRectangle($a.x/$unit,($pageHeight-$a.y-$a.h)/$unit,($a.x+$a.w)/$unit,($pageHeight-$a.y)/$unit)}
                if($a.fill){Put-Cell $shape 'FillPattern' '1';Put-Cell $shape 'FillForegnd' (RGB-Text $a.fill)}else{Put-Cell $shape 'FillPattern' '0'}
                if($a.edge){Put-Cell $shape 'LinePattern' '1';Put-Cell $shape 'LineColor' (RGB-Text $a.edge);Put-Cell $shape 'LineWeight' (In-Text ($a.weight/$unit))}else{Put-Cell $shape 'LinePattern' '0'}
                if($a.dash){Put-Cell $shape 'LinePattern' '2'}
                Put-Cell $shape 'ShdwPattern' '0'
                if($a.text){
                    $shape.Text=[string]$a.text
                    $chosen=$fontId
                    if($a.font -and $fontIds.ContainsKey([string]$a.font)){$chosen=$fontIds[[string]$a.font]}
                    if($null -ne $chosen){Put-Cell $shape 'Char.Font' ([string]$chosen);if($shape.CellExistsU('Char.AsianFont',0)){Put-Cell $shape 'Char.AsianFont' ([string]$chosen)}}
                    Put-Cell $shape 'Char.Size' (In-Text ($a.size/$unit));Put-Cell $shape 'Char.Color' (RGB-Text $a.fg)
                    Put-Cell $shape 'Char.Style' ([string](([int][bool]$a.bold)+2*([int][bool]$a.italic)))
                    $alignment=@{'left'='0';'center'='1';'right'='2'}[[string]$a.align]
                    Put-Cell $shape 'Para.HorzAlign' $alignment;Put-Cell $shape 'VerticalAlign' '1'
                    foreach($side in 'Top','Bottom','Left','Right'){Put-Cell $shape ($side+'Margin') '0 in'}
                }
            } elseif($a.kind -eq 'image'){
                $base=[IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($Scene))
                if([IO.Path]::GetFileName([string]$a.file) -ne $a.file){throw 'Expected an adjacent plot asset'}
                $shape=$page.Import([IO.Path]::Combine($base,[string]$a.file))
                if($shape.CellExistsU('LockAspect',0)){Put-Cell $shape 'LockAspect' '0'}
                Put-Cell $shape 'Width' (In-Text ($a.w/$unit));Put-Cell $shape 'Height' (In-Text ($a.h/$unit))
                Put-Cell $shape 'PinX' (In-Text (($a.x+$a.w/2)/$unit));Put-Cell $shape 'PinY' (In-Text (($pageHeight-$a.y-$a.h/2)/$unit))
            } elseif($a.kind -in 'poly','polygon'){
                [double[]]$xy=foreach($point in $a.xy){[double]$point[0]/$unit;($pageHeight-[double]$point[1])/$unit}
                try{$shape=$page.DrawPolyline([ref]$xy,[int16]0)}catch{$shape=$page.DrawPolyline($xy,[int16]0)}
                Put-Cell $shape 'LinePattern' '1'
                if($a.kind -eq 'polygon' -and $a.fill){Put-Cell $shape 'FillPattern' '1';Put-Cell $shape 'FillForegnd' (RGB-Text $a.fill)}else{Put-Cell $shape 'FillPattern' '0'}
                Put-Cell $shape 'LineColor' (RGB-Text $a.edge);Put-Cell $shape 'LineWeight' (In-Text ($a.weight/$unit))
                if($a.dash){Put-Cell $shape 'LinePattern' '2'}
            } else {
                $shape=$page.DrawLine($a.x/$unit,($pageHeight-$a.y)/$unit,$a.x2/$unit,($pageHeight-$a.y2)/$unit)
                Put-Cell $shape 'LineColor' (RGB-Text $a.edge);Put-Cell $shape 'LineWeight' (In-Text ($a.weight/$unit))
                if($a.dash){Put-Cell $shape 'LinePattern' '2'}
                if($a.arrow){Put-Cell $shape 'EndArrow' '4';Put-Cell $shape 'EndArrowSize' '2'}
                if($a.src){$shape.CellsU('BeginX').GlueToPos($byName[[string]$a.src],0.5,0)}
                if($a.dst){$shape.CellsU('EndX').GlueToPos($byName[[string]$a.dst],0.5,1)}
            }
            $shape.NameU=[string]$a.name; $byName[[string]$a.name]=$shape
        }
    }
    $doc.SaveAs($docPath)
    for($i=1;$i -le $doc.Pages.Count;$i++){
        $doc.Pages.Item($i).Export([IO.Path]::Combine($fullOut,('page-{0:00}.svg' -f $i)))
    }
    [pscustomobject]@{file=$docPath;pages=$doc.Pages.Count;visioVersion=$app.Version;build=$app.Build;session=(Get-Process -Id $PID).SessionId;computer=$env:COMPUTERNAME} |
        ConvertTo-Json | Set-Content -LiteralPath ([IO.Path]::Combine($fullOut,'visio-run.json')) -Encoding UTF8
    Write-Output $docPath
} finally {
    if($doc){try{$doc.Saved=$true;$doc.Close()}catch{Write-Verbose $_}}
    if($app){try{$app.Quit()}catch{Write-Verbose $_}}
}
