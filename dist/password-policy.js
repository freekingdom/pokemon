export const PASSWORD_REQUIREMENTS='密码须为8至128位，包含英文大写字母、小写字母、数字和特殊字符，且不能包含空格。';
export const PASSWORD_RULES=[
 {label:'8～128位',test:value=>value.length>=8&&value.length<=128},
 {label:'英文大写字母（A–Z）',test:value=>/[A-Z]/.test(value)},
 {label:'英文小写字母（a–z）',test:value=>/[a-z]/.test(value)},
 {label:'数字（0–9）',test:value=>/[0-9]/.test(value)},
 {label:'特殊字符（如 ! @ # $）',test:value=>/[\p{P}\p{S}]/u.test(value)},
 {label:'不包含空格或空白字符',test:value=>value.length>0&&!/\s/u.test(value)}
];
export function passwordError(value){return typeof value==='string'&&PASSWORD_RULES.every(rule=>rule.test(value))?'':PASSWORD_REQUIREMENTS;}
