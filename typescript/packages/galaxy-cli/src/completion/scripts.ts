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
    local cur words=() i w joined=0 out directive cands c pre
    # bash splits the line at "=" and ":" (COMP_WORDBREAKS), so \`--format=json\` is three words.
    # Put them back together, so that the program sees what was typed.
    for ((i = 0; i <= COMP_CWORD; i++)); do
        w=\${COMP_WORDS[i]}
        if ((i > 0 && joined)); then
            words[\${#words[@]} - 1]+=$w
            joined=0
        elif ((i > 0)) && [[ $w == [=:] ]]; then
            words[\${#words[@]} - 1]+=$w
            joined=1
        else
            words+=("$w")
        fi
    done
    cur=\${words[\${#words[@]} - 1]}

    out=$("\${words[0]}" __complete -- "\${words[@]:1}" 2>/dev/null) || return 0
    directive=\${out##*$'\\n'}
    directive=\${directive#:}
    [[ $directive =~ ^[0-9]+$ ]] || return 0
    cands=
    [[ $out == *$'\\n'* ]] && cands=\${out%$'\\n'*}

    # What readline replaces is the part of the word after the last "=", so drop the rest.
    pre=
    if [[ $COMP_WORDBREAKS == *=* && $cur == *=* ]]; then pre=\${cur%"\${cur##*=}"}; fi

    COMPREPLY=()
    if [[ -n $cands ]]; then
        while IFS= read -r c; do
            c=\${c%%$'\\t'*}
            c=\${c#"$pre"}
            [[ -n $c ]] || continue
            printf -v c %q "$c"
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
    # A directive of 4 says there are no file names to offer.
    (( directive & 4 )) || _files
}

if [[ $funcstack[1] == ${fn} ]]; then
    ${fn} "$@"
else
    compdef ${fn} ${name}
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
    $words = @()
    foreach ($e in $elements) {
        if ($e -is [System.Management.Automation.Language.StringConstantExpressionAst]) { $words += $e.Value }
        else { $words += $e.Extent.Text }
    }
    # The cursor is in the last element, or after a space that follows it: then the word is empty.
    if ($elements[-1].Extent.EndOffset -lt $cursorPosition) { $words += '' }
    else { $words[-1] = $wordToComplete }

    # Windows PowerShell 5.1 drops an empty argument unless it is passed as two quotes.
    $empty = if ($null -eq $PSNativeCommandArgumentPassing) { '""' } else { '' }
    $rest = @(if ($words.Count -gt 1) { $words[1..($words.Count - 1)] })
    $rest = @($rest | ForEach-Object { if ($_ -eq '') { $empty } else { $_ } })

    $out = @(& $words[0] __complete -- @rest 2>$null)
    if ($out.Count -eq 0) { return }
    $directive = 0
    if (-not [int]::TryParse($out[-1].TrimStart(':'), [ref]$directive)) { return }

    $found = $false
    for ($i = 0; $i -lt $out.Count - 1; $i++) {
        $value, $description = $out[$i] -split "\`t", 2
        if (-not $description) { $description = $value }
        $type = if ($value.StartsWith('-')) { 'ParameterName' } else { 'ParameterValue' }
        $found = $true
        [System.Management.Automation.CompletionResult]::new($value, $value, $type, $description)
    }
    # A directive of 4 says there are no file names to offer, but PowerShell offers them when it
    # gets nothing back. A word of its own, which is a space, is the only way to say "nothing".
    if (-not $found -and ($directive -band 4)) {
        [System.Management.Automation.CompletionResult]::new(' ', ' ', 'ParameterValue', ' ')
    }
}
`;
