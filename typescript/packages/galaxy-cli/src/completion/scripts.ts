/**
 * The shell side of completion. Each script is a few lines that hand the words on the command
 * line to `<program> __complete -- <words...>`, with the word under the cursor last, and show what
 * comes back: one candidate per line (`value`, or `value<TAB>description`), then `:<directive>`
 * (see `complete.ts`). Nothing about the commands is in the scripts, so they never go out of date.
 * The structure follows cobra's generated scripts, which are the model for this convention.
 */
export const SHELLS = ["bash", "zsh", "fish", "powershell"] as const;
export type CompletionShell = (typeof SHELLS)[number];

export function isShell(name: string): name is CompletionShell {
  return (SHELLS as readonly string[]).includes(name);
}

/** The script for `shell`, completing the program called `name` (`gxy` or `galaxy-cli`). */
export function completionScript(shell: CompletionShell, name: string): string {
  // The name goes into shell code, so it is checked, not escaped: a bin name is never anything else.
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name)) throw new Error(`Cannot complete a program called "${name}"`);
  const fn = `_${name.replace(/[^A-Za-z0-9]/g, "_")}_complete`;
  const make = { bash, zsh, fish, powershell }[shell];
  return make(name, fn).replace(/^\n/, "");
}

const bash = (name: string, fn: string) => `
# bash completion for ${name}
#
#   source <(${name} completion bash)
#
# Each TAB runs \`${name} __complete\`, which reads the command tree, so this needs no regenerating.

${fn}() {
    local line=\${COMP_LINE:0:COMP_POINT} words=() val= started=0 quote= qval= esc=0 brk lastbrk= i c
    local out directive cands pre
    # Split the line up to the cursor into words, as the shell will, rather than using COMP_WORDS:
    # bash also splits at every character in COMP_WORDBREAKS ("=", ":" and "@" among them), which
    # would cut \`--inputs=@data/x\` into five pieces, and it leaves quotes on. The word under the
    # cursor is last, and empty after a space. Along the way, note where bash will start replacing
    # that word: after the last unquoted break character, or after an opening quote still open.
    brk=\${COMP_WORDBREAKS//[[:space:]\\"\\']/}
    for ((i = 0; i < \${#line}; i++)); do
        c=\${line:i:1}
        if ((esc)); then
            esc=0
            if [[ $quote == '"' ]]; then case $c in '"' | '\\' | '$' | $'\\x60') ;; *) val+='\\' ;; esac; fi
            val+=$c
        elif [[ $quote == "'" ]]; then
            if [[ $c == "'" ]]; then quote=; else val+=$c; fi
        elif [[ $quote == '"' ]]; then
            case $c in
                '"') quote= ;;
                '\\') esc=1 ;;
                *) val+=$c ;;
            esac
        else
            case $c in
                [[:space:]])
                    if ((started)); then words+=("$val"); val= started=0 lastbrk=; fi ;;
                "'" | '"') quote=$c qval=$val started=1 ;;
                '\\') esc=1 started=1 ;;
                *)
                    val+=$c started=1
                    if [[ -n $brk && $brk == *"$c"* ]]; then
                        # readline keeps a "$" or "@" that breaks the word as the start of what it
                        # replaces (its "special prefixes"), and drops any other break character.
                        case $c in '$' | '@') lastbrk=\${val%?} ;; *) lastbrk=$val ;; esac
                    fi ;;
            esac
        fi
    done
    words+=("$val")

    out=$("\${words[0]}" __complete -- "\${words[@]:1}" 2>/dev/null) || return 0
    directive=\${out##*$'\\n'}
    directive=\${directive#:}
    [[ $directive =~ ^[0-9]+$ ]] || return 0
    cands=
    [[ $out == *$'\\n'* ]] && cands=\${out%$'\\n'*}

    # What readline replaces is only the part of the word after that point, so drop the rest.
    pre=$lastbrk
    [[ -n $quote ]] && pre=$qval

    COMPREPLY=()
    if [[ -n $cands ]]; then
        while IFS= read -r c; do
            c=\${c%%$'\\t'*}
            c=\${c#"$pre"}
            [[ -n $c ]] || continue
            if [[ $quote == "'" ]]; then
                c=\${c//\\'/\\'\\\\\\'\\'}
            elif [[ $quote == '"' ]]; then
                c=\${c//\\\\/\\\\\\\\}; c=\${c//\\"/\\\\\\"}; c=\${c//\\$/\\\\\\$}; c=\${c//$'\\x60'/\\\\$'\\x60'}
            else
                printf -v c %q "$c"
                # \`%q\` escapes a leading "~", which would stop the shell expanding it.
                [[ $c == '\\~'* ]] && c=\${c#'\\'}
            fi
            COMPREPLY+=("$c")
        done <<<"$cands"
    fi

    if type -t compopt >/dev/null 2>&1; then
        ((directive & 2)) && compopt -o nospace
        # File names are the fallback; a directive of 4 says there are none to offer.
        ((directive & 4)) && compopt +o default
    fi
    return 0
}

complete -o default -F ${fn} ${name}
`;

const zsh = (name: string, fn: string) => `
#compdef ${name}
# zsh completion for ${name}
#
#   source <(${name} completion zsh)        # after compinit, or
#   ${name} completion zsh > "\${fpath[1]}/_${name}"
#
# Each TAB runs \`${name} __complete\`, which reads the command tree, so this needs no regenerating.

${fn}() {
    local -a out lines described extra
    local directive line

    out=("\${(@f)$("\${words[1]}" __complete -- "\${(@)words[2,CURRENT-1]}" "$PREFIX" 2>/dev/null)}")
    (( \${#out} )) || return 1
    directive=\${out[-1]#:}
    lines=("\${(@)out[1,-2]}")

    for line in "\${lines[@]}"; do
        if [[ $line == *$'\\t'* ]]; then
            described+=("\${\${line%%$'\\t'*}//:/\\\\:}:\${line#*$'\\t'}")
        else
            described+=("\${line//:/\\\\:}")
        fi
    done

    if (( \${#described} )); then
        (( directive & 2 )) && extra=(-S '')
        _describe -t ${name}-values '${name}' described "\${extra[@]}"
        return
    fi
    # A directive of 4 says there are no file names to offer. For \`--file-path=./o\`, PREFIX is the
    # whole word, so move the \`--file-path=\` out of it first, or _files has nothing to match.
    if [[ $PREFIX == -*=* ]]; then compset -P '*='; fi
    (( directive & 4 )) || _files
}

if [[ $funcstack[1] == ${fn} ]]; then
    ${fn} "$@"
elif (( $+functions[compdef] )); then
    compdef ${fn} ${name}
else
    print -u2 -r -- "${name} completion: compinit has not run, so there is nothing to register with; run 'autoload -U compinit; compinit' first."
fi
`;

const fish = (name: string, fn: string) => `
# fish completion for ${name}
#
#   ${name} completion fish > ~/.config/fish/completions/${name}.fish
#
# Each TAB runs \`${name} __complete\`, which reads the command tree, so this needs no regenerating.

function ${fn}_prepare
    set -g ${fn}_results
    set -l tokens (commandline -opc)
    set -l cur (commandline -ct)
    set -l out ($tokens[1] __complete -- $tokens[2..-1] "$cur" 2>/dev/null)
    test (count $out) -gt 0; or return 1

    set -l directive (string replace -r '^:' '' -- $out[-1])
    string match -qr '^[0-9]+$' -- $directive; or return 1
    set -e out[-1]
    set -g ${fn}_results $out

    # Show our own list when there is one, or when a directive of 4 says there are no files to
    # offer. Otherwise fail, so that fish completes file names.
    if test (count $out) -gt 0; or test (math "bitand($directive, 4)") -ne 0
        return 0
    end
    return 1
end

complete -c ${name} -n '${fn}_prepare' -f -a '$${fn}_results'
`;

const powershell = (name: string, fn: string) => `
# powershell completion for ${name}
#
#   ${name} completion powershell | Out-String | Invoke-Expression
#
# Each TAB runs \`${name} __complete\`, which reads the command tree, so this needs no regenerating.

Register-ArgumentCompleter -Native -CommandName '${name}' -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)

    $elements = @($commandAst.CommandElements | Where-Object { $_.Extent.StartOffset -lt $cursorPosition })
    if ($elements.Count -eq 0) { return }
    # A word's value is what it says without its quotes, which is what the program should see.
    $words = @()
    foreach ($e in $elements) {
        if ($e -is [System.Management.Automation.Language.StringConstantExpressionAst]) { $words += $e.Value }
        else { $words += $e.Extent.Text }
    }
    # The cursor is in the last element, or after a space that follows it: then the word is empty.
    # PowerShell hands over a word that is still being quoted with its quotes on (and a closing one
    # it has added), so match nothing: take the value from the syntax tree, and remember the quote
    # to put back around what is offered.
    $quote = ''
    $last = $elements[-1]
    if ($last.Extent.EndOffset -lt $cursorPosition) { $words += '' }
    elseif ($last -is [System.Management.Automation.Language.StringConstantExpressionAst] -and $last.Extent.EndOffset -le $cursorPosition) {
        if ($last.Extent.Text -match '^[''"]') { $quote = $last.Extent.Text[0] }
    }
    else { $words[-1] = $wordToComplete }

    # An empty argument only reaches the program in Standard passing. Windows PowerShell 5.1 and
    # Legacy drop it unless it is passed as two quotes. In PowerShell 7.3+ on Windows the default,
    # Windows, is Standard except for cmd.exe and files ending .bat, .cmd, .js, .vbs or .wsf (npm
    # installs a global program as a .cmd shim), which get Legacy. In Standard, two quotes would
    # arrive as two quotes.
    # https://learn.microsoft.com/powershell/module/microsoft.powershell.core/about/about_parsing
    $mode = $PSNativeCommandArgumentPassing
    $legacy = $null -eq $mode -or $mode -eq 'Legacy'
    # What runs is what Get-Command finds first. npm's .ps1 shim, which PowerShell prefers to the
    # .cmd beside it, is a script: it gets the words as PowerShell values and hands them to
    # node.exe, which gets Standard, so there the empty word is sent as it is.
    if (-not $legacy -and $mode -eq 'Windows') {
        $first = Get-Command $words[0] -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -eq $first -or $first.CommandType -ne 'ExternalScript') {
            $app = Get-Command $words[0] -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            $legacy = $null -ne $app -and $app.Source -match '(^|[\\\\/])(cmd|cscript|wscript)\\.exe$|\\.(bat|cmd|js|vbs|wsf)$'
        }
    }
    $empty = if ($legacy) { '""' } else { '' }
    $rest = @(if ($words.Count -gt 1) { $words[1..($words.Count - 1)] })
    $rest = @($rest | ForEach-Object { if ($_ -eq '') { $empty } else { $_ } })

    # The \`--\` is quoted so that it is a string argument. Bare, PowerShell's binder takes it as the
    # end-of-parameters marker and drops it when \`${name}\` is a .ps1 script (npm's \`${name}.ps1\`
    # shim, which forwards \`$args\`), so the program would get the words with no \`--\` before them.
    # A native command or a .cmd gets the same \`--\` either way. The same word inside \`@rest\` is
    # not affected, because splatted elements are values and not syntax.
    $out = @(& $words[0] __complete '--' @rest 2>$null)
    if ($out.Count -eq 0) { return }
    $directive = 0
    if (-not [int]::TryParse($out[-1].TrimStart(':'), [ref]$directive)) { return }

    $found = $false
    for ($i = 0; $i -lt $out.Count - 1; $i++) {
        $value, $description = $out[$i] -split "\`t", 2
        if (-not $description) { $description = $value }
        $type = if ($value.StartsWith('-')) { 'ParameterName' } else { 'ParameterValue' }
        $found = $true
        # What goes on the line has to be one word to PowerShell: inside the quote the person
        # opened, or in single quotes if it has a space or anything else PowerShell would read, or
        # starts with an "@" and so would be read as a splat.
        $text = $value
        if ($quote -eq "'" -or ($quote -eq '' -and ($value -match '[\\s''"\\x60$;|&(){}<>,#]' -or ($value.StartsWith('@') -and -not $value.Contains('/'))))) {
            $text = "'" + $value.Replace("'", "''") + "'"
        }
        elseif ($quote -eq '"') { $text = '"' + ($value -replace '([\x60"$])', '\x60$1') + '"' }
        [System.Management.Automation.CompletionResult]::new($text, $value, $type, $description)
    }
    # A directive of 4 says there are no file names to offer, but PowerShell offers them when it
    # gets nothing back. The only way to say "nothing" is one candidate that changes nothing: the
    # word as it stands, or a space when there is none.
    if (-not $found -and ($directive -band 4)) {
        $same = if ($wordToComplete -eq '') { ' ' } else { $wordToComplete }
        [System.Management.Automation.CompletionResult]::new($same, $same, 'ParameterValue', ' ')
    }
}
`;
