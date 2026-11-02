use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/**
Structured receipt data extracted by the local LLM.

Every field is nullable: the model must use `null` for anything it cannot
read from the OCR text rather than guessing. Serialized camelCase so the
Rust field names match the frontend JSON exactly.
*/
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReceiptFields {
    #[serde(default)]
    pub merchant: Option<String>,
    #[serde(default)]
    pub address: Option<String>,
    #[serde(default)]
    pub date: Option<String>,
    #[serde(default)]
    pub currency: Option<String>,
    #[serde(default)]
    pub total: Option<f64>,
    #[serde(default)]
    pub tax: Option<f64>,
    #[serde(default)]
    pub payment_method: Option<String>,
    #[serde(default)]
    pub items: Vec<ReceiptItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReceiptItem {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub qty: f64,
    #[serde(default)]
    pub price: f64,
}

/// Minimum usefulness bar: a receipt with no field set at all is an empty
/// `{}` — treat that as extraction failure, not success (observed: the
/// model emits a valid-but-empty object under schema constraint).
impl ReceiptFields {
    pub fn is_empty(&self) -> bool {
        self.merchant.is_none()
            && self.address.is_none()
            && self.date.is_none()
            && self.currency.is_none()
            && self.total.is_none()
            && self.tax.is_none()
            && self.payment_method.is_none()
            && self.items.is_empty()
    }
}

/// Deterministic embedding input: a compact, structured summary when
/// fields were extracted, otherwise the raw OCR text. Used later by the
/// semantic-search stage (spec: "merchant + items + total + date").
pub fn summary_text(fields: Option<&ReceiptFields>, raw_text: &str) -> String {
    let Some(f) = fields else { return raw_text.to_string() };
    let mut parts = Vec::new();
    if let Some(m) = &f.merchant {
        parts.push(m.clone());
    }
    if let Some(t) = f.total {
        parts.push(format!("total {t}"));
    }
    for i in &f.items {
        parts.push(i.name.clone());
    }
    if let Some(d) = &f.date {
        parts.push(d.clone());
    }
    if parts.is_empty() {
        return raw_text.to_string();
    }
    parts.join(" | ")
}
