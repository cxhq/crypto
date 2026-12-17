// Exercise the expansion without a circular dependency on cx-erase.
extern crate self as cx_erase;

use core::marker::PhantomData as Marker;

trait Erase {
    fn erase(&mut self);
}

struct Field<'a>(&'a std::cell::Cell<u8>, u8);

impl Erase for Field<'_> {
    fn erase(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}

#[derive(cx_erase_derive::Erase)]
struct Pair<T>(T, T);

#[derive(cx_erase_derive::Erase)]
enum Message<T> {
    Data { first: T, rest: Pair<T> },
    Empty,
}

#[test]
fn erase_visits_active_fields_once_in_order() {
    let order = std::cell::Cell::new(0);
    let mut message = Message::Data {
        first: Field(&order, 1),
        rest: Pair(Field(&order, 2), Field(&order, 3)),
    };
    message.erase();
    assert_eq!(order.get(), 123);

    message = Message::Empty;
    message.erase();
    assert_eq!(order.get(), 123);
}

impl Erase for u8 {
    fn erase(&mut self) {
        *self = 0;
    }
}

impl<T: Erase> Erase for Box<T> {
    fn erase(&mut self) {
        (**self).erase();
    }
}

#[test]
fn recursive_alias_erases_the_whole_list() {
    type Tail<T> = Box<List<T>>;
    #[derive(cx_erase_derive::Erase)]
    enum List<T> {
        End,
        More(T, Tail<T>),
    }

    let mut list = List::More(1u8, Box::new(List::More(2, Box::new(List::End))));
    list.erase();
    assert!(matches!(list, List::More(0, tail) if matches!(*tail, List::More(0, _))));
}

impl<T> Erase for Marker<T> {
    fn erase(&mut self) {}
}

#[test]
fn explicit_clause_supports_a_renamed_marker() {
    struct Tag;
    #[derive(cx_erase_derive::Erase)]
    #[erase(where Marker<T>: Erase)]
    struct Tagged<T>(u8, Marker<T>);

    let mut value = Tagged(7, Marker::<Tag>);
    value.erase();
    assert_eq!(value.0, 0);
}

#[test]
fn projections_without_generic_type_parameters() {
    struct Layout<const N: usize>;
    trait Format<'a> {
        type Item;
    }
    impl<'a> Format<'a> for Layout<1> {
        type Item = u8;
    }

    #[derive(cx_erase_derive::Erase)]
    struct Block<const N: usize>(<Layout<N> as Format<'static>>::Item)
    where
        Layout<N>: Format<'static>;

    #[derive(cx_erase_derive::Erase)]
    struct Frame<'a>(<Layout<1> as Format<'a>>::Item)
    where
        Layout<1>: Format<'a>;

    let mut block = Block::<1>(9);
    let mut frame = Frame(5u8);
    block.erase();
    frame.erase();
    assert_eq!((block.0, frame.0), (0, 0));
}
