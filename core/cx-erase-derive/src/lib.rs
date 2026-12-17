#![doc = include_str!("../README.md")]

mod dependency;

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::visit::{self, Visit};
use syn::{parse_macro_input, parse_quote, Attribute, Data, DeriveInput, Generics, TypePath};

/// Erases the fields of a struct or the active enum variant in declaration order.
/// Each field must be aligned for a mutable reference, including in packed structs.
///
/// The derive infers `Erase` bounds on type parameters and associated types
/// used in fields. It recognizes `PhantomData` by its final path segment.
/// If imported as `Marker`, put `#[erase(where Marker<T>: Erase)]` on the
/// struct or enum to replace the inferred bounds. The type's own bounds
/// still apply and every field is still erased.
#[proc_macro_derive(Erase, attributes(erase))]
pub fn derive_erase(input: TokenStream) -> TokenStream {
    expand(input, "cx-erase")
}

// A re-export alone cannot resolve ::cx_erase in a crate depending only on cx-core.
#[doc(hidden)]
#[proc_macro_derive(EraseViaCore, attributes(erase))]
pub fn derive_via_core(input: TokenStream) -> TokenStream {
    expand(input, "cx-core")
}

fn expand(input: TokenStream, package: &str) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = &input.ident;
    let krate = dependency::ident(package);
    let trait_path = quote!(::#krate::Erase);
    let mut generics = input.generics;

    if let Err(error) = add_bounds(&mut generics, &input.attrs, &input.data, &trait_path) {
        return error.to_compile_error().into();
    }

    let body = match &input.data {
        Data::Struct(data) => {
            let members = data.fields.members();
            quote! { #(#trait_path::erase(&mut self.#members);)* }
        }
        Data::Enum(data) if data.variants.is_empty() => Tokens::new(),
        Data::Enum(data) => {
            let arms = data.variants.iter().map(|variant| {
                let v = &variant.ident;
                let members = variant.fields.members();
                // Field names can also name statics in the caller's scope.
                let bindings: Vec<_> = (0..variant.fields.len())
                    .map(|i| format_ident!("__cx_erase_field_{}", i, span = Span::mixed_site()))
                    .collect();
                quote! {
                    Self::#v { #(#members: #bindings),* } => {
                        #(#trait_path::erase(#bindings);)*
                    }
                }
            });
            quote! { match self { #(#arms),* } }
        }
        Data::Union(_) => {
            return syn::Error::new_spanned(name, "Erase cannot be derived for a union")
                .to_compile_error()
                .into();
        }
    };

    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    quote! {
        impl #impl_generics #trait_path for #name #ty_generics #where_clause {
            fn erase(&mut self) {
                #body
            }
        }
    }
    .into()
}

fn add_bounds(
    generics: &mut Generics,
    attrs: &[Attribute],
    data: &Data,
    trait_path: &Tokens,
) -> syn::Result<()> {
    let mut clauses = attrs.iter().filter(|a| a.path().is_ident("erase"));
    let explicit = clauses
        .next()
        .map(|a| a.parse_args::<syn::WhereClause>())
        .transpose()?;
    if let Some(extra) = clauses.next() {
        return Err(syn::Error::new_spanned(
            extra,
            "duplicate Erase where clause",
        ));
    }

    // Requiring a whole field to implement Erase can be circular through an alias.
    // Infer bounds on the generic inputs and associated types instead.
    struct Bounds<'g, 'a> {
        generics: &'g Generics,
        paths: Vec<&'a TypePath>,
        misplaced: Option<&'a Attribute>,
    }

    impl<'a> Visit<'a> for Bounds<'_, 'a> {
        fn visit_attribute(&mut self, attr: &'a Attribute) {
            if attr.path().is_ident("erase") {
                self.misplaced = Some(attr);
            }
        }

        fn visit_type_path(&mut self, ty: &'a TypePath) {
            let path = &ty.path;
            let parameter = path.leading_colon.is_none()
                && self
                    .generics
                    .type_params()
                    .any(|p| p.ident == path.segments[0].ident);
            if ty.qself.is_some() || parameter {
                // In T::Value, only the associated type needs to implement Erase.
                self.paths.push(ty);
            } else if !path
                .segments
                .last()
                .is_some_and(|s| s.ident == "PhantomData")
            {
                visit::visit_type_path(self, ty);
            }
        }
    }

    let mut bounds = Bounds {
        generics,
        paths: Vec::new(),
        misplaced: None,
    };
    bounds.visit_data(data);
    if let Some(attr) = bounds.misplaced {
        return Err(syn::Error::new_spanned(
            attr,
            "put #[erase(where ...)] on the struct or enum",
        ));
    }
    if let Some(clause) = explicit {
        generics
            .make_where_clause()
            .predicates
            .extend(clause.predicates);
    } else if !generics.params.is_empty() {
        for ty in bounds.paths {
            generics
                .make_where_clause()
                .predicates
                .push(parse_quote!(#ty: #trait_path));
        }
    }
    Ok(())
}

#[test]
fn rejects_duplicate_or_misplaced_clauses() {
    let inputs: [DeriveInput; 3] = [
        parse_quote! {
            #[erase(where T: Erase)]
            #[erase(where T: Copy)]
            struct Key<T>(T);
        },
        parse_quote! { struct Key<T>(#[erase(where T: Erase)] T); },
        parse_quote! { enum Key<T> { #[erase(where T: Erase)] Value(T) } },
    ];
    for mut item in inputs {
        assert!(add_bounds(&mut item.generics, &item.attrs, &item.data, &quote!(Erase)).is_err());
    }
}
